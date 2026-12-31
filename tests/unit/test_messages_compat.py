"""Tests for bidirectional Anthropic Messages ↔ OpenAI Chat Completions conversion."""

import json
from collections.abc import Sequence
from typing import Any, Literal

import pytest
from anthropic.types import CodeExecutionToolResultBlock, ServerToolUseBlock
from openai.types.completion_usage import CompletionTokensDetails as OpenAICompletionTokensDetails
from openai.types.completion_usage import CompletionUsage as OpenAICompletionUsage
from openai.types.completion_usage import PromptTokensDetails as OpenAIPromptTokensDetails
from pydantic import BaseModel

from any_llm.exceptions import InvalidRequestError
from any_llm.types.completion import (
    CacheCreationTokenDetails,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CompletionTokensDetails,
    CompletionUsage,
    Function,
    PromptTokensDetails,
    Reasoning,
)
from any_llm.types.messages import (
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    InputJSONDelta,
    MessagesParams,
    MessageStartEvent,
    SignatureDelta,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ToolUseBlock,
)
from any_llm.utils.messages_compat import (
    BRIDGED_THINKING_SIGNATURE,
    StreamingState,
    _cached_tokens_from_usage,
    _convert_assistant_blocks_to_openai,
    _convert_system_to_openai,
    _convert_tools_to_openai,
    _convert_user_blocks_to_openai,
    chat_completion_chunk_to_message_stream_events,
    chat_completion_to_message_response,
    close_open_blocks,
    messages_params_to_completion_params,
    prepare_blocks_for_native_messages,
    split_cached_input_tokens,
    without_bridged_thinking_signatures,
)
from any_llm.utils.structured_output import normalize_output_config


def test_basic_text_message_conversion() -> None:
    """Test converting a simple text message from Anthropic to OpenAI format."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    assert result["model_id"] == "claude-3-5-sonnet"
    assert result["max_tokens"] == 1024
    assert len(result["messages"]) == 1
    assert result["messages"][0]["role"] == "user"
    assert result["messages"][0]["content"] == "Hello"


def test_output_format_type_passes_through_as_response_format() -> None:
    """A structured-output type is forwarded to the bridge as the completion response_format."""

    class Schema(BaseModel):
        city: str

    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format=Schema,
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] is Schema


def test_output_config_dict_translated_to_json_schema_response_format() -> None:
    """A raw Anthropic output_config dict becomes an OpenAI json_schema response_format."""
    output_config = {"format": {"type": "json_schema", "schema": {"title": "City", "type": "object"}}}
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format=output_config,
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "City", "schema": {"title": "City", "type": "object"}},
    }


def test_output_config_title_becomes_valid_json_schema_name() -> None:
    """A title is free text, while a json_schema name allows only letters, digits, underscores and dashes."""
    schema = {"title": "Weather report", "type": "object"}
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"format": {"type": "json_schema", "schema": schema}},
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Weather_report", "schema": schema},
    }


def test_output_config_without_title_uses_structured_output_name() -> None:
    """A schema with no title falls back to the default json_schema name."""
    output_config = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format=output_config,
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "structured_output", "schema": {"type": "object"}},
    }


def test_system_message_prepended() -> None:
    """Test that system message is prepended as a system role message."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        system="You are helpful.",
    )
    result = messages_params_to_completion_params(params)
    assert result["messages"][0] == {"role": "system", "content": "You are helpful."}
    assert result["messages"][1]["role"] == "user"


def test_system_string_unchanged() -> None:
    """Test that a plain string system value is passed through unchanged."""
    result = _convert_system_to_openai("You are helpful.")
    assert result == "You are helpful."


def test_system_block_list_flattened() -> None:
    """Test that a list of system content blocks is flattened to a string."""
    system = [{"type": "text", "text": "You are a helpful assistant."}]
    result = _convert_system_to_openai(system)
    assert result == "You are a helpful assistant."


def test_system_block_list_with_cache_control_stripped() -> None:
    """Test that cache_control markers are removed when flattening system blocks."""
    system = [
        {
            "type": "text",
            "text": "You are a helpful assistant.",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    result = _convert_system_to_openai(system)
    assert result == "You are a helpful assistant."
    assert "cache_control" not in str(result)


def test_system_multiple_blocks_concatenated() -> None:
    """Test that multiple text blocks in system are concatenated."""
    system = [
        {"type": "text", "text": "You are helpful. "},
        {"type": "text", "text": "Be concise."},
    ]
    result = _convert_system_to_openai(system)
    assert result == "You are helpful. Be concise."


def test_system_mixed_block_types_text_extracted() -> None:
    """Test that only text blocks are extracted, non-text blocks are ignored."""
    system = [
        {"type": "text", "text": "Be helpful. "},
        {"type": "image", "source": "ignored"},
        {"type": "text", "text": "Be concise."},
    ]
    result = _convert_system_to_openai(system)
    assert result == "Be helpful. Be concise."


def test_system_empty_block_list() -> None:
    """Test that an empty system block list returns an empty string."""
    system: list[dict[str, Any]] = []
    result = _convert_system_to_openai(system)
    assert result == ""


def test_system_block_without_text_field() -> None:
    """Test that blocks without a 'text' field contribute empty strings."""
    system = [
        {"type": "text", "text": "Hello"},
        {"type": "text"},  # Missing 'text' field
        {"type": "text", "text": " world"},
    ]
    result = _convert_system_to_openai(system)
    assert result == "Hello world"


def test_system_content_block_in_messages_params() -> None:
    """Test converting MessagesParams with system content blocks."""
    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": "You are a helpful assistant.",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ],
    )
    result = messages_params_to_completion_params(params)
    assert result["messages"][0] == {
        "role": "system",
        "content": "You are a helpful assistant.",
    }


def test_system_no_cache_control_in_output() -> None:
    """Test that cache_control never appears in the completion params output."""
    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "test"}],
        max_tokens=1024,
        system=[
            {"type": "text", "text": "System ", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "prompt", "cache_control": {"type": "ephemeral"}},
        ],
    )
    result = messages_params_to_completion_params(params)
    result_str = str(result)
    assert "cache_control" not in result_str


def test_tool_conversion_to_openai() -> None:
    """Test Anthropic tool format → OpenAI function tool format."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "What's the weather?"}],
        max_tokens=1024,
        tools=[
            {
                "name": "get_weather",
                "description": "Get weather info",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }
        ],
    )
    result = messages_params_to_completion_params(params)
    assert len(result["tools"]) == 1
    tool = result["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "get_weather"
    assert tool["function"]["parameters"]["type"] == "object"


def test_tool_choice_auto() -> None:
    """Test tool_choice auto conversion."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        tool_choice={"type": "auto"},
    )
    result = messages_params_to_completion_params(params)
    assert result["tool_choice"] == "auto"


def test_tool_choice_any() -> None:
    """Test tool_choice 'any' → 'required' conversion."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        tool_choice={"type": "any"},
    )
    result = messages_params_to_completion_params(params)
    assert result["tool_choice"] == "required"


def test_tool_choice_none() -> None:
    """Test tool_choice 'none' conversion."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        tool_choice={"type": "none"},
    )
    result = messages_params_to_completion_params(params)
    assert result["tool_choice"] == "none"


def test_tool_choice_specific_tool() -> None:
    """Test tool_choice for a specific tool → OpenAI function format."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        tool_choice={"type": "tool", "name": "get_weather"},
    )
    result = messages_params_to_completion_params(params)
    assert result["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


def test_stop_sequences_to_stop() -> None:
    """Test stop_sequences → stop conversion."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        stop_sequences=["END", "STOP"],
    )
    result = messages_params_to_completion_params(params)
    assert result["stop"] == ["END", "STOP"]


def test_thinking_enabled_to_reasoning_effort() -> None:
    """Test thinking config → reasoning_effort conversion."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        thinking={"type": "enabled", "budget_tokens": 8192},
    )
    result = messages_params_to_completion_params(params)
    assert result["reasoning_effort"] == "medium"


def test_thinking_disabled_to_reasoning_none() -> None:
    """Test thinking disabled → reasoning_effort none."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        thinking={"type": "disabled"},
    )
    result = messages_params_to_completion_params(params)
    assert result["reasoning_effort"] == "none"


def test_tool_use_message_conversion() -> None:
    """Test assistant tool_use content blocks → OpenAI tool_calls format."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_123", "name": "get_weather", "input": {"city": "London"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "call_123", "content": "Sunny, 20°C"},
                ],
            },
        ],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    # First message: user
    assert result["messages"][0]["role"] == "user"
    assert result["messages"][0]["content"] == "What's the weather?"

    # Assistant message should have tool_calls
    assistant_msg = result["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert len(assistant_msg["tool_calls"]) == 1
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(assistant_msg["tool_calls"][0]["function"]["arguments"]) == {"city": "London"}

    # Tool result → role: tool
    tool_msg = result["messages"][2]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_123"
    assert tool_msg["content"] == "Sunny, 20°C"


def test_image_block_conversion() -> None:
    """Test image content blocks → OpenAI image_url format."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc123"}},
                ],
            }
        ],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    user_msg = result["messages"][0]
    assert user_msg["role"] == "user"
    assert len(user_msg["content"]) == 2
    assert user_msg["content"][0]["type"] == "text"
    assert user_msg["content"][1]["type"] == "image_url"
    assert user_msg["content"][1]["image_url"]["url"] == "data:image/png;base64,abc123"


def test_chat_completion_text_response_to_message() -> None:
    """Test converting a text ChatCompletion to MessageResponse."""
    completion = ChatCompletion(
        id="chatcmpl-123",
        model="gpt-4",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content="Hello!"),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    result = chat_completion_to_message_response(completion)
    assert result.id == "chatcmpl-123"
    assert result.role == "assistant"
    assert result.stop_reason == "end_turn"
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == "Hello!"
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 5


def test_chat_completion_cached_tokens_mapped_disjointly() -> None:
    """cached_tokens is reported as cache_read_input_tokens and subtracted out of input_tokens.

    OpenAI's prompt_tokens is the whole prompt with cached_tokens a subset of it; Anthropic's
    two fields are disjoint. Summing them must recover the original prompt total.
    """
    completion = ChatCompletion(
        id="cmpl-1",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(
            prompt_tokens=10_000,
            completion_tokens=50,
            total_tokens=10_050,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=9_600),
        ),
    )
    usage = chat_completion_to_message_response(completion).usage
    assert usage.input_tokens == 400
    assert usage.cache_read_input_tokens == 9_600
    assert usage.input_tokens + usage.cache_read_input_tokens == 10_000
    assert usage.output_tokens == 50


def test_chat_completion_cache_creation_tokens_never_synthesized() -> None:
    """Automatic prefix caching has no write step, so cache_creation_input_tokens stays unset."""
    completion = ChatCompletion(
        id="cmpl-1",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=5,
            total_tokens=105,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=60),
        ),
    )
    usage = chat_completion_to_message_response(completion).usage
    assert usage.cache_creation_input_tokens is None


def test_chat_completion_preserves_canonical_cache_creation_tokens() -> None:
    """Cache writes reported in prompt_tokens_details survive the completion-to-Messages bridge."""
    completion = ChatCompletion(
        id="cmpl-cache-write",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=5,
            total_tokens=105,
            prompt_tokens_details=PromptTokensDetails(cache_write_tokens=12),
        ),
    )

    usage = chat_completion_to_message_response(completion).usage
    assert usage.cache_creation_input_tokens == 12
    assert usage.input_tokens == 88


def test_completion_usage_accepts_openai_parent_model() -> None:
    """A base OpenAI usage model remains valid when wrapped by the extended type."""
    source = OpenAICompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11)

    usage = CompletionUsage.model_validate(source)

    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 1


def test_chat_completion_without_prompt_tokens_details_reports_full_input_tokens() -> None:
    """A provider that reports no cache accounting is unchanged: input_tokens is the full prompt."""
    completion = ChatCompletion(
        id="cmpl-1",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(prompt_tokens=10_000, completion_tokens=50, total_tokens=10_050),
    )
    usage = chat_completion_to_message_response(completion).usage
    assert usage.input_tokens == 10_000
    assert usage.cache_read_input_tokens is None


def test_chat_completion_zero_cached_tokens_reports_full_input_tokens() -> None:
    """An explicit cache miss leaves input_tokens whole while preserving the zero meter."""
    completion = ChatCompletion(
        id="cmpl-1",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(
            prompt_tokens=10_000,
            completion_tokens=50,
            total_tokens=10_050,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
        ),
    )
    usage = chat_completion_to_message_response(completion).usage
    assert usage.input_tokens == 10_000
    assert usage.cache_read_input_tokens == 0


def test_split_cached_input_tokens_preserves_explicit_zero_cache() -> None:
    """An explicitly reported zero remains distinct from an absent cache meter."""
    assert split_cached_input_tokens(100, 0) == (100, 0)
    assert split_cached_input_tokens(100, None) == (100, None)
    assert split_cached_input_tokens(100, 80) == (20, 80)


def test_split_cached_input_tokens_caps_cached_at_prompt_total() -> None:
    """A cached count exceeding the prompt total is capped so input_tokens cannot go negative.

    Capping the subtrahend keeps the sum invariant: the two values still add up to prompt_tokens.
    """
    input_tokens, cache_read = split_cached_input_tokens(100, 120)
    assert input_tokens == 0
    assert cache_read == 100
    assert input_tokens + (cache_read or 0) == 100


def test_split_cached_input_tokens_floors_negative_cached_at_zero() -> None:
    """A negative cached count is floored, so input_tokens never exceeds the prompt total.

    Left unclamped, subtracting a negative would report more fresh input than the whole prompt
    and hand back a negative cache count.
    """
    input_tokens, cache_read = split_cached_input_tokens(100, -1)
    assert input_tokens == 100
    assert cache_read is None


def test_split_cached_input_tokens_subtracts_cache_writes() -> None:
    """Cache writes are part of the OpenAI prompt total, so they come out of input_tokens too."""
    assert split_cached_input_tokens(100, 20, 12) == (68, 20)
    assert split_cached_input_tokens(100, None, 12) == (88, None)
    assert split_cached_input_tokens(100, 0, 0) == (100, 0)
    assert split_cached_input_tokens(10, 20, 30) == (0, None)


def test_streaming_message_start_cached_without_prompt_total_is_not_negative() -> None:
    """A usage chunk carrying cached tokens but no prompt total must not yield negative input_tokens.

    ``prompt_tokens`` is only recorded when truthy while the cached count is recorded independently,
    so the two can go out of sync; Gemini's chunk converter defaults a missing prompt count to 0
    while still reporting a cached count.
    """
    state = StreamingState()
    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
        usage=CompletionUsage(
            prompt_tokens=0,
            completion_tokens=5,
            total_tokens=5,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=800),
        ),
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)
    start = next(e for e in events if isinstance(e, MessageStartEvent))
    assert start.message.usage.input_tokens == 0
    assert start.message.usage.cache_read_input_tokens is None


def test_cached_tokens_from_usage_preserves_presence() -> None:
    """cached_tokens reads as None when absent and preserves an explicit zero."""
    assert _cached_tokens_from_usage(CompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11)) is None
    assert (
        _cached_tokens_from_usage(
            CompletionUsage(
                prompt_tokens=10,
                completion_tokens=1,
                total_tokens=11,
                prompt_tokens_details=PromptTokensDetails(),
            )
        )
        is None
    )


@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"),
    [("tool_calls", "tool_use"), ("stop", "tool_use"), ("length", "max_tokens"), ("content_filter", "refusal")],
)
def test_chat_completion_tool_calls_response_to_message(
    finish_reason: Literal["tool_calls", "stop", "length", "content_filter"], stop_reason: str
) -> None:
    """Test converting a tool_calls ChatCompletion to MessageResponse with tool_use blocks."""
    completion = ChatCompletion(
        id="chatcmpl-456",
        model="gpt-4",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason=finish_reason,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id="call_abc",
                            type="function",
                            function=Function(name="get_weather", arguments='{"city": "London"}'),
                        )
                    ],
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )
    from any_llm.types.messages import ToolUseBlock

    result = chat_completion_to_message_response(completion)
    assert result.stop_reason == stop_reason
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, ToolUseBlock)
    assert block.name == "get_weather"
    assert block.input == {"city": "London"}
    assert block.id == "call_abc"


def test_chat_completion_reasoning_response_to_message() -> None:
    """Test converting a ChatCompletion with reasoning to MessageResponse with thinking block."""
    completion = ChatCompletion(
        id="chatcmpl-789",
        model="o1",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant",
                    content="The answer is 42.",
                    reasoning=Reasoning(content="Let me think about this..."),
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=15, completion_tokens=20, total_tokens=35),
    )
    result = chat_completion_to_message_response(completion)
    assert len(result.content) == 2
    assert isinstance(result.content[0], ThinkingBlock)
    assert result.content[0].type == "thinking"
    assert result.content[0].thinking == "Let me think about this..."
    assert result.content[0].signature == BRIDGED_THINKING_SIGNATURE
    assert result.content[1].type == "text"
    assert result.content[1].text == "The answer is 42."


def test_finish_reason_mapping() -> None:
    """Test all finish_reason → stop_reason mappings."""
    from any_llm.utils.messages_compat import _finish_reason_to_stop_reason

    assert _finish_reason_to_stop_reason("stop") == "end_turn"
    assert _finish_reason_to_stop_reason("length") == "max_tokens"
    assert _finish_reason_to_stop_reason("tool_calls") == "tool_use"


def test_streaming_text_events() -> None:
    """Test streaming conversion produces correct event lifecycle for text."""
    state = StreamingState()

    # First chunk with content
    chunk1 = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hello"), finish_reason=None)],
    )
    events1 = chat_completion_chunk_to_message_stream_events(chunk1, state)
    types1 = [e.type for e in events1]
    assert "message_start" in types1
    assert "content_block_start" in types1
    assert "content_block_delta" in types1

    # Verify text delta content
    from any_llm.types.messages import ContentBlockDeltaEvent, TextDelta

    text_delta = next(e for e in events1 if e.type == "content_block_delta")
    assert isinstance(text_delta, ContentBlockDeltaEvent)
    assert isinstance(text_delta.delta, TextDelta)
    assert text_delta.delta.text == "Hello"

    # Final chunk with finish_reason
    chunk2 = ChatCompletionChunk(
        id="chunk-2",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
    )
    events2 = chat_completion_chunk_to_message_stream_events(chunk2, state)
    types2 = [e.type for e in events2]
    assert types2 == ["content_block_stop"]
    assert state.stop_reason == "end_turn"


def test_streaming_tool_call_events() -> None:
    """Test streaming conversion for tool calls."""
    from any_llm.types.completion import ChoiceDeltaToolCall, ChoiceDeltaToolCallFunction

    state = StreamingState()

    # First chunk: message start + tool call start
    chunk1 = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            id="call_123",
                            function=ChoiceDeltaToolCallFunction(name="get_weather", arguments=""),
                        )
                    ]
                ),
                finish_reason=None,
            )
        ],
    )
    events1 = chat_completion_chunk_to_message_stream_events(chunk1, state)
    assert any(e.type == "content_block_start" for e in events1)
    start_event = next(e for e in events1 if e.type == "content_block_start")
    assert start_event.content_block is not None
    assert start_event.content_block.type == "tool_use"
    assert start_event.content_block.name == "get_weather"

    # Second chunk: tool call arguments
    chunk2 = ChatCompletionChunk(
        id="chunk-2",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=0,
                            function=ChoiceDeltaToolCallFunction(arguments='{"city":"London"}'),
                        )
                    ]
                ),
                finish_reason=None,
            )
        ],
    )
    from any_llm.types.messages import ContentBlockDeltaEvent, InputJSONDelta

    events2 = chat_completion_chunk_to_message_stream_events(chunk2, state)
    delta_event = next(e for e in events2 if e.type == "content_block_delta")
    assert isinstance(delta_event, ContentBlockDeltaEvent)
    assert isinstance(delta_event.delta, InputJSONDelta)
    assert delta_event.delta.partial_json == '{"city":"London"}'


def _tool_calls_chunk(*tool_calls: ChoiceDeltaToolCall) -> ChatCompletionChunk:
    """Build a chunk whose only delta content is the given tool-call fragments."""
    return ChatCompletionChunk(
        id="chunk",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(tool_calls=list(tool_calls)), finish_reason=None)],
    )


def test_streaming_parallel_tool_calls_route_arguments_by_tool_index() -> None:
    """Argument fragments follow tool_calls[].index instead of the most recently opened block.

    Providers may announce every parallel tool call before streaming any arguments, so routing
    every delta to the newest block would file one tool's arguments under another tool's block.
    """
    state = StreamingState()

    announce = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments="")
        ),
        ChoiceDeltaToolCall(index=1, id="call_b", function=ChoiceDeltaToolCallFunction(name="get_time", arguments="")),
    )
    starts = [
        e for e in chat_completion_chunk_to_message_stream_events(announce, state) if e.type == "content_block_start"
    ]
    assert len(starts) == 2
    for start, expected_index, expected_name in zip(starts, [0, 1], ["get_weather", "get_time"], strict=True):
        assert isinstance(start, ContentBlockStartEvent)
        assert start.index == expected_index
        assert isinstance(start.content_block, ToolUseBlock)
        assert start.content_block.name == expected_name

    interleaved = [
        _tool_calls_chunk(ChoiceDeltaToolCall(index=1, function=ChoiceDeltaToolCallFunction(arguments='{"tz":'))),
        _tool_calls_chunk(
            ChoiceDeltaToolCall(index=0, function=ChoiceDeltaToolCallFunction(arguments='{"city":"Paris"}'))
        ),
        _tool_calls_chunk(ChoiceDeltaToolCall(index=1, function=ChoiceDeltaToolCallFunction(arguments='"UTC"}'))),
    ]
    partial_json: dict[int, str] = {}
    for chunk in interleaved:
        for event in chat_completion_chunk_to_message_stream_events(chunk, state):
            assert isinstance(event, ContentBlockDeltaEvent)
            assert isinstance(event.delta, InputJSONDelta)
            partial_json[event.index] = partial_json.get(event.index, "") + event.delta.partial_json

    assert json.loads(partial_json[0]) == {"city": "Paris"}
    assert json.loads(partial_json[1]) == {"tz": "UTC"}


def test_streaming_parallel_tool_calls_stop_every_block() -> None:
    """Both parallel tool_use blocks are closed once the turn finishes."""
    state = StreamingState()
    announce = _tool_calls_chunk(
        ChoiceDeltaToolCall(index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather")),
        ChoiceDeltaToolCall(index=1, id="call_b", function=ChoiceDeltaToolCallFunction(name="get_time")),
    )
    chat_completion_chunk_to_message_stream_events(announce, state)

    finish = ChatCompletionChunk(
        id="chunk-final",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="tool_calls")],
    )
    events = chat_completion_chunk_to_message_stream_events(finish, state)
    assert len(events) == 2
    assert [(e.type, e.index) for e in events if isinstance(e, ContentBlockStopEvent)] == [
        ("content_block_stop", 0),
        ("content_block_stop", 1),
    ]
    assert state.stop_reason == "tool_use"


def test_streaming_tool_call_id_repeated_reuses_the_same_block() -> None:
    """Providers that resend the id on every fragment must not open a block per fragment."""
    state = StreamingState()
    first = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments='{"city":')
        )
    )
    chat_completion_chunk_to_message_stream_events(first, state)
    second = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments='"Paris"}')
        )
    )
    events = chat_completion_chunk_to_message_stream_events(second, state)

    assert len(events) == 1
    assert isinstance(events[0], ContentBlockDeltaEvent)
    assert events[0].index == 0
    assert state.current_block_index == 0


def test_streaming_new_tool_call_on_a_used_index_gets_its_own_block() -> None:
    """Some converters, such as xAI's, number calls within a chunk, so a new id and name at a used index is a new call."""
    state = StreamingState()
    calls = [("call_a", "get_weather", '{"city":"Paris"}'), ("call_b", "get_time", '{"zone":"CET"}')]
    chunk = _tool_calls_chunk(
        *[
            ChoiceDeltaToolCall(
                index=0,
                id=call_id,
                type="function",
                function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
            )
            for call_id, name, arguments in calls
        ]
    )

    events = [*chat_completion_chunk_to_message_stream_events(chunk, state), *close_open_blocks(state)]

    starts = [
        (e.index, e.content_block)
        for e in events
        if isinstance(e, ContentBlockStartEvent) and isinstance(e.content_block, ToolUseBlock)
    ]
    assert [(index, block.id, block.name) for index, block in starts] == [
        (0, "call_a", "get_weather"),
        (1, "call_b", "get_time"),
    ]
    deltas = [
        (e.index, e.delta.partial_json)
        for e in events
        if isinstance(e, ContentBlockDeltaEvent) and isinstance(e.delta, InputJSONDelta)
    ]
    assert deltas == [(0, '{"city":"Paris"}'), (1, '{"zone":"CET"}')]
    assert [e.index for e in events if isinstance(e, ContentBlockStopEvent)] == [0, 1]


def test_streaming_new_id_without_a_name_on_a_used_index_stays_on_the_same_block() -> None:
    """A fragment with a different id but no name continues the call at its index, as in the accumulator."""
    state = StreamingState()
    first = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments='{"city":')
        )
    )
    chat_completion_chunk_to_message_stream_events(first, state)
    second = _tool_calls_chunk(
        ChoiceDeltaToolCall(index=0, id="call_other", function=ChoiceDeltaToolCallFunction(arguments='"Paris"}'))
    )

    events = chat_completion_chunk_to_message_stream_events(second, state)

    assert len(events) == 1
    assert [(e.type, e.index) for e in events if not isinstance(e, MessageStartEvent)] == [("content_block_delta", 0)]
    assert state.tool_call_ids == {0: "call_a"}


def test_streaming_new_tool_call_on_a_used_index_after_the_tool_section_closed() -> None:
    """A new call at a used index whose block already closed opens a block without stopping one twice."""
    state = StreamingState()
    first = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments="{}")
        )
    )
    chat_completion_chunk_to_message_stream_events(first, state)
    close_open_blocks(state)
    second = _tool_calls_chunk(
        ChoiceDeltaToolCall(index=0, id="call_b", function=ChoiceDeltaToolCallFunction(name="get_time", arguments="{}"))
    )

    events = chat_completion_chunk_to_message_stream_events(second, state)

    assert [(e.type, e.index) for e in events if not isinstance(e, MessageStartEvent)] == [
        ("content_block_start", 1),
        ("content_block_delta", 1),
    ]
    assert len(events) == 2


def test_streaming_tool_call_arguments_without_a_known_index_are_dropped() -> None:
    """A fragment for an index that was never announced is not filed under the open tool block."""
    state = StreamingState()
    announce = _tool_calls_chunk(
        ChoiceDeltaToolCall(index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather"))
    )
    chat_completion_chunk_to_message_stream_events(announce, state)

    orphan = _tool_calls_chunk(ChoiceDeltaToolCall(index=7, function=ChoiceDeltaToolCallFunction(arguments="{}")))
    assert chat_completion_chunk_to_message_stream_events(orphan, state) == []


def _delta_chunk(delta: ChoiceDelta, finish_reason: Literal["tool_calls"] | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chunk",
        model="deepseek-v4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
    )


def _accumulate_tool_inputs(events: Sequence[object]) -> dict[int, str]:
    """Return each tool_use block's input as it stands at its content_block_stop.

    Events are consumed in order, as a client that parses tool input at block stop would, and
    a delta for a block that is not open, or input_json_delta for a non-tool block, fails.
    """
    open_blocks: dict[int, str] = {}
    tool_blocks: set[int] = set()
    inputs: dict[int, str] = {}
    for e in events:
        if isinstance(e, ContentBlockStartEvent):
            assert e.index not in open_blocks
            open_blocks[e.index] = ""
            if isinstance(e.content_block, ToolUseBlock):
                tool_blocks.add(e.index)
        elif isinstance(e, ContentBlockDeltaEvent):
            assert e.index in open_blocks, f"delta for block {e.index}, which is not open"
            if isinstance(e.delta, InputJSONDelta):
                assert e.index in tool_blocks
                open_blocks[e.index] += e.delta.partial_json
        elif isinstance(e, ContentBlockStopEvent):
            partial_json = open_blocks.pop(e.index)
            if e.index in tool_blocks:
                inputs[e.index] = partial_json
    assert not open_blocks
    return inputs


def test_streaming_empty_content_beside_tool_call_keeps_arguments_on_the_tool_block() -> None:
    """content="" on every chunk (DeepSeek on Fireworks) opens no text block and loses no arguments."""
    state = StreamingState()
    chunks = [
        _delta_chunk(ChoiceDelta(reasoning=Reasoning(content="Look it up."))),
        _delta_chunk(ChoiceDelta(content="")),
        _delta_chunk(
            ChoiceDelta(
                content="",
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments="")
                    )
                ],
            )
        ),
        _delta_chunk(
            ChoiceDelta(
                content="",
                tool_calls=[ChoiceDeltaToolCall(index=0, function=ChoiceDeltaToolCallFunction(arguments='{"city":'))],
            )
        ),
        _delta_chunk(
            ChoiceDelta(
                content="",
                tool_calls=[ChoiceDeltaToolCall(index=0, function=ChoiceDeltaToolCallFunction(arguments='"Paris"}'))],
            )
        ),
        _delta_chunk(ChoiceDelta(content=""), finish_reason="tool_calls"),
    ]
    events = [e for chunk in chunks for e in chat_completion_chunk_to_message_stream_events(chunk, state)]
    events.extend(close_open_blocks(state))

    assert _block_event_indexes(events) == [
        ("content_block_start", 0),
        ("content_block_delta", 0),
        ("content_block_delta", 0),
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_delta", 1),
        ("content_block_delta", 1),
        ("content_block_stop", 1),
    ]
    starts = [e for e in events if isinstance(e, ContentBlockStartEvent)]
    assert [type(e.content_block) for e in starts] == [ThinkingBlock, ToolUseBlock]
    assert json.loads(_accumulate_tool_inputs(events)[1]) == {"city": "Paris"}
    assert state.stop_reason == "tool_use"


def test_streaming_parallel_tool_calls_with_empty_content_route_by_tool_index() -> None:
    """Interleaved fragments of parallel calls, each beside content="", land on their own blocks."""
    state = StreamingState()
    chunks = [
        _delta_chunk(
            ChoiceDelta(
                content="",
                tool_calls=[
                    ChoiceDeltaToolCall(index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather")),
                    ChoiceDeltaToolCall(index=1, id="call_b", function=ChoiceDeltaToolCallFunction(name="get_time")),
                ],
            )
        ),
        _delta_chunk(
            ChoiceDelta(
                content="",
                tool_calls=[ChoiceDeltaToolCall(index=1, function=ChoiceDeltaToolCallFunction(arguments='{"tz":'))],
            )
        ),
        _delta_chunk(
            ChoiceDelta(
                content="",
                tool_calls=[
                    ChoiceDeltaToolCall(index=0, function=ChoiceDeltaToolCallFunction(arguments='{"city":"Rome"}')),
                    ChoiceDeltaToolCall(index=1, function=ChoiceDeltaToolCallFunction(arguments='"UTC"}')),
                ],
            )
        ),
        _delta_chunk(ChoiceDelta(content=""), finish_reason="tool_calls"),
    ]
    events = [e for chunk in chunks for e in chat_completion_chunk_to_message_stream_events(chunk, state)]

    inputs = _accumulate_tool_inputs(events)
    assert json.loads(inputs[0]) == {"city": "Rome"}
    assert json.loads(inputs[1]) == {"tz": "UTC"}
    assert not any(isinstance(e, ContentBlockStartEvent) and e.content_block.type == "text" for e in events)


def test_streaming_text_mid_tool_call_is_held_until_the_tool_block_stops() -> None:
    """Text between argument fragments waits for the tool block, which gets every fragment before its stop."""
    state = StreamingState()
    chunks = [
        _delta_chunk(
            ChoiceDelta(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments='{"ci')
                    )
                ]
            )
        ),
        _delta_chunk(ChoiceDelta(content="Checking.")),
        _delta_chunk(
            ChoiceDelta(
                tool_calls=[ChoiceDeltaToolCall(index=0, function=ChoiceDeltaToolCallFunction(arguments='ty":"Oslo"}'))]
            )
        ),
    ]
    chunks += [
        _delta_chunk(ChoiceDelta(content=" Done.")),
        _delta_chunk(ChoiceDelta(), finish_reason="tool_calls"),
    ]
    events = [e for chunk in chunks for e in chat_completion_chunk_to_message_stream_events(chunk, state)]

    assert json.loads(_accumulate_tool_inputs(events)[0]) == {"city": "Oslo"}
    assert _block_event_indexes(events) == [
        ("content_block_start", 0),
        ("content_block_delta", 0),
        ("content_block_delta", 0),
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_delta", 1),
        ("content_block_stop", 1),
    ]
    text_deltas = [e.delta for e in events if isinstance(e, ContentBlockDeltaEvent) and e.index == 1]
    assert [d.text for d in text_deltas if isinstance(d, TextDelta)] == ["Checking. Done."]
    assert state.stop_reason == "tool_use"


def test_close_open_blocks_emits_held_text_when_the_stream_ends_without_finish() -> None:
    """Text held back in a tool section is not lost when no finish_reason closes the section."""
    state = StreamingState()
    chunks = [
        _tool_calls_chunk(
            ChoiceDeltaToolCall(
                index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather", arguments="{}")
            )
        ),
        _delta_chunk(ChoiceDelta(content="Checking.")),
    ]
    events: list[Any] = [e for chunk in chunks for e in chat_completion_chunk_to_message_stream_events(chunk, state)]
    events.extend(close_open_blocks(state))

    assert _accumulate_tool_inputs(events) == {0: "{}"}
    assert [e.type for e in events[-3:]] == ["content_block_start", "content_block_delta", "content_block_stop"]
    assert all(e.index == 1 for e in events[-3:])
    assert close_open_blocks(state) == []


def test_streaming_unknown_tool_fragment_is_not_sent_to_a_text_block() -> None:
    """An argument fragment with no tool block to go to is dropped rather than filed under text."""
    state = StreamingState()
    chat_completion_chunk_to_message_stream_events(_delta_chunk(ChoiceDelta(content="Hi")), state)

    orphan = _tool_calls_chunk(ChoiceDeltaToolCall(index=3, function=ChoiceDeltaToolCallFunction(arguments="{}")))
    assert chat_completion_chunk_to_message_stream_events(orphan, state) == []


def test_chat_completion_with_empty_content_and_tool_call_has_no_text_block() -> None:
    """content="" beside a tool call adds no empty text block to the non-streaming response."""
    completion = ChatCompletion(
        id="chatcmpl-1",
        model="deepseek-v4",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls",
                message=ChatCompletionMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id="call_a",
                            type="function",
                            function=Function(name="get_weather", arguments='{"city":"Paris"}'),
                        )
                    ],
                ),
            )
        ],
    )
    response = chat_completion_to_message_response(completion)

    assert len(response.content) == 1
    block = response.content[0]
    assert isinstance(block, ToolUseBlock)
    assert block.input == {"city": "Paris"}


def test_assistant_empty_text_beside_tool_use_converts_to_null_content() -> None:
    """A replayed empty text block next to a tool_use sends content=None, not ""."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "text", "text": ""},
            {"type": "tool_use", "id": "call_a", "name": "get_weather", "input": {"city": "Paris"}},
        ]
    )
    assert result[0]["content"] is None
    assert result[0]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'


def test_assistant_empty_text_alone_keeps_empty_string_content() -> None:
    """Without tool calls an empty text block stays "", so the message still has content."""
    result = _convert_assistant_blocks_to_openai([{"type": "text", "text": ""}])
    assert result[0]["content"] == ""
    assert "tool_calls" not in result[0]


def test_close_open_blocks_closes_every_open_tool_block() -> None:
    """A stream that ends without a finish_reason still closes all parallel tool blocks."""
    state = StreamingState()
    announce = _tool_calls_chunk(
        ChoiceDeltaToolCall(index=0, id="call_a", function=ChoiceDeltaToolCallFunction(name="get_weather")),
        ChoiceDeltaToolCall(index=1, id="call_b", function=ChoiceDeltaToolCallFunction(name="get_time")),
    )
    chat_completion_chunk_to_message_stream_events(announce, state)

    assert [(e.type, e.index) for e in close_open_blocks(state)] == [
        ("content_block_stop", 0),
        ("content_block_stop", 1),
    ]
    assert close_open_blocks(state) == []


def test_optional_params_not_included_when_none() -> None:
    """Test that optional params like temperature aren't included when not set."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    assert "temperature" not in result
    assert "top_p" not in result
    assert "stop" not in result
    assert "tools" not in result


def test_stream_requests_include_usage() -> None:
    """Streaming requests ask the backend for usage, otherwise OpenAI-compatible
    providers omit it and the streamed bridge reports zero tokens."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        stream=True,
    )
    result = messages_params_to_completion_params(params)
    assert result["stream"] is True
    assert result["stream_options"] == {"include_usage": True}


def test_non_stream_omits_stream_options() -> None:
    """A non-streaming request has no usage-only chunk to request."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        stream=False,
    )
    result = messages_params_to_completion_params(params)
    assert result["stream"] is False
    assert "stream_options" not in result


def test_unset_stream_omits_stream_options() -> None:
    """When stream is unset, neither stream nor stream_options is included."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    assert "stream" not in result
    assert "stream_options" not in result


def test_temperature_and_top_p_passed_through() -> None:
    """Test that temperature and top_p are passed when set."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        temperature=0.7,
        top_p=0.9,
    )
    result = messages_params_to_completion_params(params)
    assert result["temperature"] == 0.7
    assert result["top_p"] == 0.9


def test_output_format_not_included_when_none() -> None:
    """Test that response_format is omitted from completion params when output_format is unset."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    assert "response_format" not in result


def test_output_format_passed_through_as_response_format() -> None:
    """Test that output_format is forwarded to the bridge as completion response_format."""
    from pydantic import BaseModel

    class City(BaseModel):
        name: str

    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        output_format=City,
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] is City


def test_budget_to_reasoning_effort_minimal() -> None:
    """Test budget <= 1024 maps to 'minimal'."""
    from any_llm.utils.messages_compat import _budget_to_reasoning_effort

    assert _budget_to_reasoning_effort(512) == "minimal"
    assert _budget_to_reasoning_effort(1024) == "minimal"


def test_budget_to_reasoning_effort_low() -> None:
    """Test budget 1025-2048 maps to 'low'."""
    from any_llm.utils.messages_compat import _budget_to_reasoning_effort

    assert _budget_to_reasoning_effort(1025) == "low"
    assert _budget_to_reasoning_effort(2048) == "low"


def test_budget_to_reasoning_effort_high() -> None:
    """Test budget 8193-24576 maps to 'high'."""
    from any_llm.utils.messages_compat import _budget_to_reasoning_effort

    assert _budget_to_reasoning_effort(8193) == "high"
    assert _budget_to_reasoning_effort(24576) == "high"


def test_budget_to_reasoning_effort_xhigh() -> None:
    """Test budget > 24576 maps to 'xhigh'."""
    from any_llm.utils.messages_compat import _budget_to_reasoning_effort

    assert _budget_to_reasoning_effort(24577) == "xhigh"
    assert _budget_to_reasoning_effort(100000) == "xhigh"


def test_tool_choice_unknown_type_defaults_to_auto() -> None:
    """Test unknown tool_choice type falls back to 'auto'."""
    from any_llm.utils.messages_compat import _convert_tool_choice_to_openai

    assert _convert_tool_choice_to_openai({"type": "unknown_type"}) == "auto"


def test_finish_reason_none_maps_to_end_turn() -> None:
    """Test None finish_reason maps to 'end_turn'."""
    from any_llm.utils.messages_compat import _finish_reason_to_stop_reason

    assert _finish_reason_to_stop_reason(None) == "end_turn"


def test_finish_reason_content_filter() -> None:
    """Test content_filter and function_call finish_reason mappings."""
    from any_llm.utils.messages_compat import _finish_reason_to_stop_reason

    assert _finish_reason_to_stop_reason("content_filter") == "refusal"
    assert _finish_reason_to_stop_reason("function_call") == "tool_use"


def test_finish_reason_unknown_defaults_to_end_turn() -> None:
    """Test unknown finish_reason defaults to 'end_turn'."""
    from any_llm.utils.messages_compat import _finish_reason_to_stop_reason

    assert _finish_reason_to_stop_reason("some_unknown_reason") == "end_turn"


def test_message_non_list_non_string_content() -> None:
    """Test conversion when content is neither string nor list (e.g., None)."""
    from any_llm.utils.messages_compat import _convert_message_to_openai

    result = _convert_message_to_openai({"role": "user", "content": None})
    assert result == [{"role": "user", "content": None}]


def test_message_unknown_role_with_blocks() -> None:
    """Test conversion of unknown role with list content passes through as-is."""
    from any_llm.utils.messages_compat import _convert_message_to_openai

    blocks = [{"type": "text", "text": "hi"}]
    result = _convert_message_to_openai({"role": "developer", "content": blocks})
    assert result == [{"role": "developer", "content": blocks}]


def test_assistant_blocks_text_only() -> None:
    """Test assistant message with only text blocks and no tool_calls."""
    from any_llm.utils.messages_compat import _convert_assistant_blocks_to_openai

    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"},
        ]
    )
    assert len(result) == 1
    assert result[0]["content"] == "Hello world"
    assert "tool_calls" not in result[0]


def test_assistant_blocks_tool_only() -> None:
    """Test assistant message with only tool_use blocks has content=None."""
    from any_llm.utils.messages_compat import _convert_assistant_blocks_to_openai

    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "tool_use", "id": "call_1", "name": "fn", "input": {}},
        ]
    )
    assert result[0]["content"] is None
    assert len(result[0]["tool_calls"]) == 1


def test_assistant_blocks_mixed_text_and_tool() -> None:
    """Test assistant message with both text and tool_use blocks."""
    from any_llm.utils.messages_compat import _convert_assistant_blocks_to_openai

    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "text", "text": "Let me check"},
            {"type": "tool_use", "id": "call_1", "name": "search", "input": {"q": "test"}},
        ]
    )
    assert result[0]["content"] == "Let me check"
    assert len(result[0]["tool_calls"]) == 1
    assert result[0]["tool_calls"][0]["function"]["name"] == "search"


def test_assistant_blocks_unknown_type_ignored() -> None:
    """Test unknown block types in assistant messages are silently ignored."""
    from any_llm.utils.messages_compat import _convert_assistant_blocks_to_openai

    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "unknown_block", "data": "something"},
        ]
    )
    assert result[0]["content"] is None
    assert "tool_calls" not in result[0]


def test_user_blocks_tool_result_with_list_content() -> None:
    """Test tool_result block where content is a list of content blocks."""
    from any_llm.utils.messages_compat import _convert_user_blocks_to_openai

    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "Result: "},
                    {"type": "text", "text": "42"},
                ],
            },
        ]
    )
    assert len(result) == 1
    assert result[0]["role"] == "tool"
    assert result[0]["content"] == "Result: 42"


def test_user_blocks_unknown_type_passed_through() -> None:
    """Test unknown block type in user message is kept as-is in content."""
    from any_llm.utils.messages_compat import _convert_user_blocks_to_openai

    result = _convert_user_blocks_to_openai(
        [
            {"type": "custom_block", "data": "value"},
        ]
    )
    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert result[0]["content"] == [{"type": "custom_block", "data": "value"}]


def test_user_blocks_mixed_text_then_tool_result() -> None:
    """Test user blocks with text followed by tool_result flushes text first."""
    from any_llm.utils.messages_compat import _convert_user_blocks_to_openai

    result = _convert_user_blocks_to_openai(
        [
            {"type": "text", "text": "Here's context"},
            {"type": "tool_result", "tool_use_id": "call_1", "content": "Done"},
        ]
    )
    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[0]["content"][0]["text"] == "Here's context"
    assert result[1]["role"] == "tool"
    assert result[1]["content"] == "Done"


def test_image_url_source_type() -> None:
    """Test image block with URL source type."""
    from any_llm.utils.messages_compat import _convert_user_blocks_to_openai

    result = _convert_user_blocks_to_openai(
        [
            {"type": "image", "source": {"type": "url", "url": "https://example.com/img.png"}},
        ]
    )
    assert result[0]["content"][0]["type"] == "image_url"
    assert result[0]["content"][0]["image_url"]["url"] == "https://example.com/img.png"


def test_chat_completion_no_choices() -> None:
    """Test converting a ChatCompletion with empty choices."""
    completion = ChatCompletion(
        id="test",
        model="test",
        created=0,
        object="chat.completion",
        choices=[],
    )
    result = chat_completion_to_message_response(completion)
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == ""
    assert result.stop_reason == "end_turn"
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0


def test_chat_completion_no_usage() -> None:
    """Test converting a ChatCompletion with no usage field."""
    completion = ChatCompletion(
        id="test",
        model="test",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="Hi"))],
    )
    result = chat_completion_to_message_response(completion)
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0


def test_chat_completion_tool_calls_invalid_json() -> None:
    """Test tool call with invalid JSON arguments falls back to empty dict."""
    completion = ChatCompletion(
        id="test",
        model="test",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id="call_1", type="function", function=Function(name="fn", arguments="not valid json{")
                        )
                    ],
                ),
            )
        ],
    )
    from any_llm.types.messages import ToolUseBlock

    result = chat_completion_to_message_response(completion)
    block = result.content[0]
    assert isinstance(block, ToolUseBlock)
    assert block.input == {}


def test_chat_completion_tool_calls_empty_arguments() -> None:
    """Test tool call with empty/None arguments falls back to empty dict."""
    from any_llm.types.messages import ToolUseBlock

    completion = ChatCompletion(
        id="test",
        model="test",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id="call_1", type="function", function=Function(name="fn", arguments="")
                        )
                    ],
                ),
            )
        ],
    )
    result = chat_completion_to_message_response(completion)
    block = result.content[0]
    assert isinstance(block, ToolUseBlock)
    assert block.input == {}


def test_streaming_usage_tracking() -> None:
    """Test that streaming state tracks usage from chunks."""
    state = StreamingState()

    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
        usage=CompletionUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    chat_completion_chunk_to_message_stream_events(chunk, state)
    assert state.input_tokens == 100
    assert state.output_tokens == 50


def test_streaming_no_choices_returns_early() -> None:
    """Test chunk with no choices only returns message_start if first."""
    state = StreamingState()

    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[],
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)
    assert len(events) == 1
    assert events[0].type == "message_start"


def test_streaming_reasoning_then_text_transition() -> None:
    """Test transition from reasoning block to text block emits block_stop + block_start."""
    state = StreamingState()

    chunk1 = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(reasoning=Reasoning(content="thinking...")),
                finish_reason=None,
            )
        ],
    )
    events1 = chat_completion_chunk_to_message_stream_events(chunk1, state)
    assert state.current_block_type == "thinking"
    assert any(e.type == "content_block_start" for e in events1)
    thinking_start = next(e for e in events1 if e.type == "content_block_start")
    assert thinking_start.content_block is not None
    assert thinking_start.content_block.type == "thinking"

    chunk2 = ChatCompletionChunk(
        id="chunk-2",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Answer"), finish_reason=None)],
    )
    events2 = chat_completion_chunk_to_message_stream_events(chunk2, state)
    types2 = [e.type for e in events2]
    assert "content_block_stop" in types2
    assert "content_block_start" in types2
    assert state.current_block_type == "text"


def test_streaming_empty_content_opens_no_block() -> None:
    """Empty string content emits no text block at all."""
    state = StreamingState()

    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=""), finish_reason=None)],
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)
    assert [e.type for e in events] == ["message_start"]
    assert state.current_block_type is None
    assert close_open_blocks(state) == []


def test_streaming_finish_reason_length() -> None:
    """Test streaming finish_reason 'length' records the correct stop_reason on state."""
    state = StreamingState()
    state.started = True
    state.current_block_index = 0
    state.current_block_type = "text"

    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="length")],
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)

    assert [e.type for e in events] == ["content_block_stop"]
    assert state.stop_reason == "max_tokens"


def test_finish_reason_content_filter_maps_to_refusal() -> None:
    """Test finish_reason='content_filter' maps to stop_reason='refusal'."""
    completion = ChatCompletion(
        id="chatcmpl-blocked",
        model="gpt-4",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="content_filter",
                message=ChatCompletionMessage(role="assistant", content="Blocked content"),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
    )
    result = chat_completion_to_message_response(completion)
    assert result.stop_reason == "refusal"


def test_message_refusal_maps_to_stop_reason_refusal_with_text_preserved() -> None:
    """Test a completion with message.refusal maps to stop_reason='refusal' with refusal text preserved."""
    completion = ChatCompletion(
        id="chatcmpl-refused",
        model="gpt-4",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    refusal="I cannot help with that request.",
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    result = chat_completion_to_message_response(completion)
    assert result.stop_reason == "refusal"
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == "I cannot help with that request."


def test_streaming_refusal_delta_maps_to_stop_reason_refusal() -> None:
    """Test streaming refusal delta maps to stop_reason='refusal' with refusal text in content."""
    state = StreamingState()

    chunk = ChatCompletionChunk(
        id="chunk-refusal",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(refusal="I cannot assist with that."),
                finish_reason=None,
            )
        ],
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)

    assert any(e.type == "content_block_start" for e in events)
    assert any(e.type == "content_block_delta" for e in events)
    delta_event = next(e for e in events if e.type == "content_block_delta")
    assert isinstance(delta_event, ContentBlockDeltaEvent)
    assert delta_event.delta.type == "text_delta"
    assert delta_event.delta.text == "I cannot assist with that."
    assert state.stop_reason == "refusal"


def test_content_filter_with_partial_content_keeps_content_and_refusal() -> None:
    """A filtered completion keeps its partial answer and appends the refusal as a separate block."""
    completion = ChatCompletion(
        id="chatcmpl-filtered",
        model="gemini-2.5-flash",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="content_filter",
                message=ChatCompletionMessage(
                    role="assistant",
                    content="partial answer",
                    refusal="Response blocked by Gemini content filtering.",
                ),
            )
        ],
    )
    result = chat_completion_to_message_response(completion)
    assert result.stop_reason == "refusal"
    assert [block.model_dump(include={"type", "text"}) for block in result.content] == [
        {"type": "text", "text": "partial answer"},
        {"type": "text", "text": "Response blocked by Gemini content filtering."},
    ]


def _refusal_chunk(
    delta: ChoiceDelta, finish_reason: Literal["stop", "content_filter"] | None = None
) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chunk-refusal",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
    )


def test_streaming_refusal_survives_terminal_stop_chunk() -> None:
    """OpenAI ends a streamed refusal with finish_reason='stop'; the stop_reason must stay 'refusal'."""
    state = StreamingState()
    events = []
    for chunk in (
        _refusal_chunk(ChoiceDelta(role="assistant", refusal="")),
        _refusal_chunk(ChoiceDelta(refusal="I cannot ")),
        _refusal_chunk(ChoiceDelta(refusal="assist with that.")),
        _refusal_chunk(ChoiceDelta(), finish_reason="stop"),
    ):
        events.extend(chat_completion_chunk_to_message_stream_events(chunk, state))

    assert state.stop_reason == "refusal"
    assert [e.type for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
    ]


def test_streaming_content_filter_without_refusal_text_maps_to_refusal() -> None:
    """A provider that reports only finish_reason='content_filter' (no refusal text) still ends with 'refusal'."""
    state = StreamingState()
    events = []
    for chunk in (
        _refusal_chunk(ChoiceDelta(role="assistant", content="partial")),
        _refusal_chunk(ChoiceDelta(), finish_reason="content_filter"),
    ):
        events.extend(chat_completion_chunk_to_message_stream_events(chunk, state))

    assert state.stop_reason == "refusal"
    assert [e.type for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
    ]


def test_streaming_content_and_refusal_in_one_chunk_use_separate_blocks() -> None:
    """A chunk carrying both partial content and a refusal emits both, each in its own text block."""
    state = StreamingState()
    events = chat_completion_chunk_to_message_stream_events(
        _refusal_chunk(
            ChoiceDelta(content="partial", refusal="Response blocked by Gemini content filtering."),
            finish_reason="content_filter",
        ),
        state,
    )

    starts = [e for e in events if isinstance(e, ContentBlockStartEvent)]
    deltas = [e for e in events if isinstance(e, ContentBlockDeltaEvent)]
    assert [e.index for e in starts] == [0, 1]
    assert [(e.index, e.delta.text) for e in deltas if e.delta.type == "text_delta"] == [
        (0, "partial"),
        (1, "Response blocked by Gemini content filtering."),
    ]
    assert state.stop_reason == "refusal"


def test_streaming_usage_cache_read_from_prompt_tokens_details() -> None:
    """A usage chunk's prompt_tokens_details.cached_tokens is recorded as cache_read on state."""
    state = StreamingState()
    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=80),
        ),
    )
    chat_completion_chunk_to_message_stream_events(chunk, state)
    assert state.cache_read_input_tokens == 80


def test_streaming_message_start_reports_cache_read_disjointly() -> None:
    """When usage rides the first chunk, message_start splits it the same way the non-streamed path does."""
    state = StreamingState()
    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=80),
        ),
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)
    start = next(e for e in events if isinstance(e, MessageStartEvent))
    assert start.message.usage.input_tokens == 20
    assert start.message.usage.cache_read_input_tokens == 80
    assert start.message.usage.input_tokens + start.message.usage.cache_read_input_tokens == 100


def test_streaming_message_start_without_cache_reports_full_input_tokens() -> None:
    """No cache accounting on the first chunk leaves message_start's input_tokens whole."""
    state = StreamingState()
    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
        usage=CompletionUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )
    events = chat_completion_chunk_to_message_stream_events(chunk, state)
    start = next(e for e in events if isinstance(e, MessageStartEvent))
    assert start.message.usage.input_tokens == 100
    assert start.message.usage.cache_read_input_tokens is None


def test_streaming_usage_preserves_zero_cached_tokens() -> None:
    """cached_tokens=0 is explicit usage and must remain distinguishable from absence."""
    state = StreamingState()
    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
        ),
    )
    chat_completion_chunk_to_message_stream_events(chunk, state)
    assert state.cache_read_input_tokens == 0


def test_streaming_usage_no_prompt_tokens_details_leaves_cache_read_unset() -> None:
    """Usage without prompt_tokens_details leaves cache_read_input_tokens at its default."""
    state = StreamingState()
    chunk = ChatCompletionChunk(
        id="chunk-1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        ),
    )
    chat_completion_chunk_to_message_stream_events(chunk, state)
    assert state.cache_read_input_tokens is None


def test_close_current_block_when_none() -> None:
    """Test _close_current_block does nothing when no block is open."""
    from any_llm.utils.messages_compat import _close_current_block

    state = StreamingState()
    events: list[Any] = []
    _close_current_block(state, events)
    assert len(events) == 0


def test_close_current_block_when_open() -> None:
    """Test _close_current_block emits stop event when block is open."""
    from any_llm.utils.messages_compat import _close_current_block

    state = StreamingState()
    state.current_block_type = "text"
    state.current_block_index = 2
    events: list[Any] = []
    _close_current_block(state, events)
    assert len(events) == 1
    assert events[0].type == "content_block_stop"
    assert events[0].index == 2
    assert state.current_block_type is None


def test_stream_param_passed_through() -> None:
    """Test that stream=True is included in conversion output."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        stream=True,
    )
    result = messages_params_to_completion_params(params)
    assert result["stream"] is True


def test_thinking_unknown_type_ignored() -> None:
    """Test that thinking config with unknown type produces no reasoning_effort."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=1024,
        thinking={"type": "something_else"},
    )
    result = messages_params_to_completion_params(params)
    assert "reasoning_effort" not in result


def test_tool_call_without_function_attribute_skipped() -> None:
    """Test that a custom tool call (no function attribute) is skipped."""
    from openai.types.chat.chat_completion_message_custom_tool_call import (
        ChatCompletionMessageCustomToolCall,
        Custom,
    )

    custom_tc = ChatCompletionMessageCustomToolCall(id="tc_1", type="custom", custom=Custom(name="my_tool", input="{}"))
    completion = ChatCompletion(
        id="test",
        model="test",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[custom_tc],
                ),
            )
        ],
        usage=CompletionUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )
    result = chat_completion_to_message_response(completion)
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == ""


def test_streaming_consecutive_text_deltas_no_extra_block_start() -> None:
    """Test that consecutive text deltas don't open a new block."""
    state = StreamingState()

    chunk1 = ChatCompletionChunk(
        id="c1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hello"), finish_reason=None)],
    )
    events1 = chat_completion_chunk_to_message_stream_events(chunk1, state)
    assert sum(1 for e in events1 if e.type == "content_block_start") == 1

    chunk2 = ChatCompletionChunk(
        id="c2",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=" world"), finish_reason=None)],
    )
    events2 = chat_completion_chunk_to_message_stream_events(chunk2, state)
    assert not any(e.type == "content_block_start" for e in events2)
    assert any(e.type == "content_block_delta" for e in events2)


def test_streaming_consecutive_thinking_deltas_no_extra_block_start() -> None:
    """Test that consecutive thinking deltas don't open a new block."""
    state = StreamingState()

    chunk1 = ChatCompletionChunk(
        id="c1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(reasoning=Reasoning(content="first thought")),
                finish_reason=None,
            )
        ],
    )
    events1 = chat_completion_chunk_to_message_stream_events(chunk1, state)
    assert sum(1 for e in events1 if e.type == "content_block_start") == 1

    chunk2 = ChatCompletionChunk(
        id="c2",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(reasoning=Reasoning(content="more thinking")),
                finish_reason=None,
            )
        ],
    )
    events2 = chat_completion_chunk_to_message_stream_events(chunk2, state)
    assert not any(e.type == "content_block_start" for e in events2)
    assert any(e.type == "content_block_delta" for e in events2)


def test_streaming_usage_with_zero_tokens() -> None:
    """Test that zero-value token counts don't overwrite previously tracked values."""
    state = StreamingState()
    state.started = True
    state.input_tokens = 100
    state.output_tokens = 50

    chunk = ChatCompletionChunk(
        id="c1",
        model="gpt-4",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
        usage=CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )
    chat_completion_chunk_to_message_stream_events(chunk, state)
    assert state.input_tokens == 100
    assert state.output_tokens == 50


def test_completion_usage_accepts_nested_openai_parent_models() -> None:
    """OpenAI SDK instances validate into the extended usage and prompt details types."""
    source = OpenAICompletionUsage(
        prompt_tokens=10,
        completion_tokens=1,
        total_tokens=11,
        prompt_tokens_details=OpenAIPromptTokensDetails(cached_tokens=4, cache_write_tokens=2),
    )

    from_model = CompletionUsage.model_validate(source)
    from_field = CompletionUsage.model_validate(
        {
            "prompt_tokens": 10,
            "completion_tokens": 1,
            "total_tokens": 11,
            "prompt_tokens_details": OpenAIPromptTokensDetails(cached_tokens=4),
        }
    )
    completion = ChatCompletion.model_validate(
        {
            "id": "cmpl-parent",
            "model": "some-model",
            "created": 0,
            "object": "chat.completion",
            "choices": [],
            "usage": source,
        }
    )

    assert isinstance(from_model.prompt_tokens_details, PromptTokensDetails)
    assert from_model.prompt_tokens_details.cache_write_tokens == 2
    assert isinstance(from_field.prompt_tokens_details, PromptTokensDetails)
    assert from_field.prompt_tokens_details.cached_tokens == 4
    assert isinstance(completion.usage, CompletionUsage)


def test_completion_usage_accepts_openai_completion_tokens_details() -> None:
    """An OpenAI completion details instance validates into the subclass that carries image_tokens."""
    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "total_tokens": 18,
            "completion_tokens_details": OpenAICompletionTokensDetails(reasoning_tokens=3, audio_tokens=5),
        }
    )
    from_model = CompletionUsage.model_validate(
        OpenAICompletionUsage(
            prompt_tokens=10,
            completion_tokens=8,
            total_tokens=18,
            completion_tokens_details=OpenAICompletionTokensDetails(reasoning_tokens=3),
        )
    )

    assert isinstance(usage.completion_tokens_details, CompletionTokensDetails)
    assert usage.completion_tokens_details.reasoning_tokens == 3
    assert usage.completion_tokens_details.audio_tokens == 5
    assert usage.completion_tokens_details.image_tokens is None
    assert isinstance(from_model.completion_tokens_details, CompletionTokensDetails)
    assert from_model.completion_tokens_details.reasoning_tokens == 3


def test_completion_usage_keeps_provider_cache_meters_on_the_wire() -> None:
    """Provider counters with no OpenAI equivalent survive serialization unchanged."""
    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_cache_hit_tokens": 80,
            "prompt_cache_miss_tokens": 20,
        }
    )

    dumped = usage.model_dump()
    assert dumped["prompt_cache_hit_tokens"] == 80
    assert dumped["prompt_cache_miss_tokens"] == 20


def test_completion_usage_without_cache_data_serializes_unchanged() -> None:
    """Providers that report no cache accounting keep the OpenAI usage shape on the wire."""
    plain = CompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11)
    openai_shape = OpenAICompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11)

    assert plain.model_dump() == openai_shape.model_dump()
    assert json.loads(plain.model_dump_json()) == json.loads(openai_shape.model_dump_json())


def test_completion_usage_serializes_reported_inference_geo() -> None:
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=1, total_tokens=11, inference_geo="us")

    assert usage.model_dump()["inference_geo"] == "us"
    assert json.loads(usage.model_dump_json())["inference_geo"] == "us"
    assert CompletionUsage.model_validate_json(usage.model_dump_json()).inference_geo == "us"
    assert "inference_geo" in CompletionUsage.model_json_schema(mode="serialization")["properties"]


def test_prompt_tokens_details_round_trips_cache_write_ttl() -> None:
    usage = CompletionUsage(
        prompt_tokens=10,
        completion_tokens=1,
        total_tokens=11,
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=0,
            cache_write_tokens=6,
            cache_creation_token_details=CacheCreationTokenDetails(ephemeral_5m_input_tokens=6),
        ),
    )

    dumped = usage.model_dump(exclude_none=True)
    assert dumped["prompt_tokens_details"] == {
        "cached_tokens": 0,
        "cache_write_tokens": 6,
        "cache_creation_token_details": {"ephemeral_5m_input_tokens": 6},
    }
    assert CompletionUsage.model_validate(json.loads(usage.model_dump_json())) == usage


def test_chat_completion_preserves_cache_creation_ttl_details() -> None:
    """Cache write totals and TTL buckets survive the completion-to-Messages bridge."""
    completion = ChatCompletion(
        id="cmpl-cache-write",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=5,
            total_tokens=105,
            prompt_tokens_details=PromptTokensDetails(
                cache_write_tokens=12,
                cache_creation_token_details=CacheCreationTokenDetails(
                    ephemeral_5m_input_tokens=7,
                    ephemeral_1h_input_tokens=5,
                ),
            ),
        ),
    )

    usage = chat_completion_to_message_response(completion).usage
    assert usage.input_tokens == 88
    assert usage.cache_creation_input_tokens == 12
    assert usage.cache_creation is not None
    assert usage.cache_creation.ephemeral_5m_input_tokens == 7
    assert usage.cache_creation.ephemeral_1h_input_tokens == 5


def test_chat_completion_wrappers_validate_raw_cache_details() -> None:
    """Raw dictionaries produce the typed prompt details on completions and chunks."""
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "total_tokens": 11,
        "prompt_tokens_details": {
            "cached_tokens": 4,
            "cache_write_tokens": 3,
            "cache_creation_token_details": {"ephemeral_1h_input_tokens": 3},
        },
    }
    completion = ChatCompletion.model_validate(
        {
            "id": "raw",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [],
            "usage": usage,
        }
    )
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "raw",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test",
            "choices": [],
            "usage": usage,
        }
    )

    for wrapped in (completion.usage, chunk.usage):
        assert wrapped is not None
        assert wrapped.prompt_tokens_details is not None
        assert wrapped.prompt_tokens_details.cache_write_tokens == 3
        ttl = wrapped.prompt_tokens_details.cache_creation_token_details
        assert isinstance(ttl, CacheCreationTokenDetails)
        assert ttl.ephemeral_1h_input_tokens == 3


def test_streaming_usage_preserves_cache_creation_details() -> None:
    chunk = ChatCompletionChunk(
        id="c-cache",
        model="claude",
        created=0,
        object="chat.completion.chunk",
        choices=[],
        usage=CompletionUsage(
            prompt_tokens=100,
            completion_tokens=5,
            total_tokens=105,
            prompt_tokens_details=PromptTokensDetails(
                cache_write_tokens=12,
                cache_creation_token_details=CacheCreationTokenDetails(
                    ephemeral_5m_input_tokens=7,
                    ephemeral_1h_input_tokens=5,
                ),
            ),
        ),
    )
    state = StreamingState()
    events = chat_completion_chunk_to_message_stream_events(chunk, state)

    assert state.cache_creation_input_tokens == 12
    assert state.cache_creation is not None
    assert state.cache_creation.ephemeral_5m_input_tokens == 7
    start = next(e for e in events if isinstance(e, MessageStartEvent))
    assert start.message.usage.input_tokens == 88
    assert start.message.usage.cache_creation_input_tokens == 12
    assert start.message.usage.cache_creation is not None
    assert start.message.usage.cache_creation.ephemeral_1h_input_tokens == 5


def test_partial_cache_creation_ttl_does_not_break_messages_bridge() -> None:
    """A single reported TTL bucket cannot fill Anthropic's two-field CacheCreation, so it is omitted."""
    details = PromptTokensDetails(
        cache_write_tokens=12,
        cache_creation_token_details=CacheCreationTokenDetails(ephemeral_5m_input_tokens=12),
    )
    completion = ChatCompletion(
        id="cmpl-partial-ttl",
        model="some-model",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="hi"))],
        usage=CompletionUsage(prompt_tokens=100, completion_tokens=5, total_tokens=105, prompt_tokens_details=details),
    )
    message_usage = chat_completion_to_message_response(completion).usage
    assert message_usage.cache_creation_input_tokens == 12
    assert message_usage.cache_creation is None

    chunk = ChatCompletionChunk(
        id="c-partial-ttl",
        model="some-model",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
        usage=CompletionUsage(prompt_tokens=100, completion_tokens=5, total_tokens=105, prompt_tokens_details=details),
    )
    state = StreamingState()
    start = next(
        e for e in chat_completion_chunk_to_message_stream_events(chunk, state) if isinstance(e, MessageStartEvent)
    )
    assert start.message.usage.cache_creation_input_tokens == 12
    assert start.message.usage.cache_creation is None
    assert state.cache_creation is None


def test_output_config_bare_format_object_translated_to_json_schema_response_format() -> None:
    """The bare Anthropic format object, without the output_config wrapper, is accepted."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"type": "json_schema", "schema": {"title": "City", "type": "object"}},
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "City", "schema": {"title": "City", "type": "object"}},
    }


def test_output_config_without_schema_raises() -> None:
    """A dict with no schema in either shape is rejected instead of forwarding an empty schema."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"format": {"type": "json_schema"}},
    )
    with pytest.raises(InvalidRequestError, match="carries no JSON schema"):
        messages_params_to_completion_params(params)


def test_output_config_with_empty_schema_raises() -> None:
    """An explicitly empty schema constrains nothing, so it is rejected rather than forwarded."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"type": "json_schema", "schema": {}},
    )
    with pytest.raises(InvalidRequestError, match="carries no JSON schema"):
        messages_params_to_completion_params(params)


def test_output_config_with_non_dict_schema_raises() -> None:
    """A schema of the wrong type is rejected rather than forwarded as-is."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"type": "json_schema", "schema": "not-a-schema"},
    )
    with pytest.raises(InvalidRequestError, match="carries no JSON schema"):
        messages_params_to_completion_params(params)


def test_tool_choice_disable_parallel_tool_use_sets_parallel_tool_calls_false() -> None:
    """Anthropic's sequential-tool-use switch becomes the OpenAI parallel_tool_calls flag."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
    )
    result = messages_params_to_completion_params(params)
    assert result["tool_choice"] == "auto"
    assert result["parallel_tool_calls"] is False


def test_tool_choice_disable_parallel_tool_use_applies_to_any_type() -> None:
    """The flag is independent of the tool_choice type it arrived on."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        tool_choice={"type": "any", "disable_parallel_tool_use": True},
    )
    result = messages_params_to_completion_params(params)
    assert result["tool_choice"] == "required"
    assert result["parallel_tool_calls"] is False


def test_tool_choice_without_disable_parallel_tool_use_omits_parallel_tool_calls() -> None:
    """A tool_choice that does not disable parallel use leaves the OpenAI flag unset."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        tool_choice={"type": "auto"},
    )
    result = messages_params_to_completion_params(params)
    assert "parallel_tool_calls" not in result


def test_tool_choice_disable_parallel_tool_use_false_omits_parallel_tool_calls() -> None:
    """An explicit false is not a request to disable parallel tool use."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        tool_choice={"type": "auto", "disable_parallel_tool_use": False},
    )
    result = messages_params_to_completion_params(params)
    assert "parallel_tool_calls" not in result


def test_assistant_blocks_thinking_becomes_reasoning_content() -> None:
    """A replayed thinking block survives as reasoning_content next to the visible text."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "2 plus 2 is 4", "signature": "sig-abc"},
            {"type": "text", "text": "4"},
        ]
    )
    assert result[0]["content"] == "4"
    assert result[0]["reasoning_content"] == "2 plus 2 is 4"


def test_assistant_blocks_thinking_signature_travels_in_extra_content() -> None:
    """The signature uses the extra_content side-channel the Anthropic provider reads."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "considering", "signature": "sig-abc"},
        ]
    )
    assert result[0]["extra_content"] == {"anthropic": {"signature": "sig-abc"}}


def test_assistant_blocks_thinking_signature_round_trips_to_anthropic() -> None:
    """The emitted message is what the Anthropic provider needs to rebuild the block whole."""
    pytest.importorskip("anthropic")
    from any_llm.providers.anthropic.utils import _build_anthropic_thinking_block

    converted = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "considering", "signature": "sig-abc"},
            {"type": "text", "text": "done"},
        ]
    )
    rebuilt = _build_anthropic_thinking_block(converted[0])
    assert rebuilt == {"type": "thinking", "thinking": "considering", "signature": "sig-abc"}


def test_assistant_blocks_thinking_without_signature_omits_extra_content() -> None:
    """A thinking block with no signature still keeps its text and adds no side-channel."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "considering"},
        ]
    )
    assert result[0]["reasoning_content"] == "considering"
    assert "extra_content" not in result[0]


def test_assistant_blocks_thinking_with_empty_signature_omits_extra_content() -> None:
    """An empty signature is not a signature Anthropic would accept back."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "considering", "signature": ""},
        ]
    )
    assert "extra_content" not in result[0]


def test_assistant_blocks_multiple_thinking_blocks_concatenated() -> None:
    """Several thinking blocks join the same way several text blocks do."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "first "},
            {"type": "thinking", "thinking": "second"},
        ]
    )
    assert result[0]["reasoning_content"] == "first second"


def test_assistant_blocks_empty_thinking_omits_reasoning_content() -> None:
    """A thinking block with no text adds no empty reasoning_content."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": "hello"},
        ]
    )
    assert "reasoning_content" not in result[0]


def test_assistant_blocks_thinking_alongside_tool_use_preserved() -> None:
    """The agent-loop shape, thinking plus a tool call, keeps both halves."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "need the weather", "signature": "sig-1"},
            {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "London"}},
        ]
    )
    assert result[0]["content"] is None
    assert result[0]["reasoning_content"] == "need the weather"
    assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_user_blocks_tool_result_is_error_prefixes_content() -> None:
    """A failed tool result carries the error in its text, never as a message key strict backends reject."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "is_error": True,
                "content": "permission denied",
            },
        ]
    )
    assert result == [{"role": "tool", "tool_call_id": "call_1", "content": "Error: permission denied"}]


def test_user_blocks_tool_result_is_error_with_empty_content() -> None:
    """A failed tool result with no text still reads as an error."""
    result = _convert_user_blocks_to_openai(
        [
            {"type": "tool_result", "tool_use_id": "call_1", "is_error": True, "content": ""},
        ]
    )
    assert result == [{"role": "tool", "tool_call_id": "call_1", "content": "Error"}]


def test_user_blocks_tool_result_without_is_error_leaves_content() -> None:
    """A successful tool result carries no error marker."""
    result = _convert_user_blocks_to_openai(
        [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"},
        ]
    )
    assert result == [{"role": "tool", "tool_call_id": "call_1", "content": "ok"}]


def test_user_blocks_tool_result_is_error_does_not_double_prefix() -> None:
    """Tool text that already carries the marker is left as it is."""
    result = _convert_user_blocks_to_openai(
        [
            {"type": "tool_result", "tool_use_id": "call_1", "is_error": True, "content": "Error: timed out"},
        ]
    )
    assert result == [{"role": "tool", "tool_call_id": "call_1", "content": "Error: timed out"}]


def test_user_blocks_tool_result_search_result_rendered_as_text() -> None:
    """A search_result block has no OpenAI part, so its title, source and text ride the tool message."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "Found:"},
                    {
                        "type": "search_result",
                        "title": "Paris weather",
                        "source": "https://example.com/paris",
                        "content": [{"type": "text", "text": "Sunny, "}, {"type": "text", "text": "15C"}],
                    },
                    {"type": "text", "text": "Done."},
                ],
            },
        ]
    )
    assert result[0]["content"] == "Found:\nParis weather\nhttps://example.com/paris\nSunny, 15C\nDone."


def test_user_blocks_search_result_in_user_content_rendered_as_text() -> None:
    """A search_result in plain user content becomes a text part, not a raw Anthropic block."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "search_result",
                "title": "Paris weather",
                "source": "https://example.com/paris",
                "content": [{"type": "text", "text": "Sunny, 15C"}],
                "citations": {"enabled": True},
            },
            {"type": "text", "text": "What is the weather?"},
        ]
    )
    assert result == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Paris weather\nhttps://example.com/paris\nSunny, 15C"},
                {"type": "text", "text": "What is the weather?"},
            ],
        }
    ]


def test_user_blocks_tool_result_search_result_skips_missing_fields_and_non_text_parts() -> None:
    """Absent fields leave no blank lines, and only text parts of a search result are kept."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {
                        "type": "search_result",
                        "source": "https://example.com",
                        "content": [{"type": "image", "source": {}}, {"type": "text", "text": "body"}],
                    },
                ],
            },
        ]
    )
    assert result[0]["content"] == "https://example.com\nbody"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "text", "text": ""}, {"type": "tool_reference", "tool_name": "t"}], "Tool reference: t"),
        ([{"type": "search_result", "title": "", "source": "", "content": []}, {"type": "text", "text": "x"}], "x"),
        ([{"type": "tool_reference", "tool_name": "t"}, {"type": "text", "text": ""}], "Tool reference: t"),
    ],
)
def test_user_blocks_tool_result_rendered_block_separators_skip_empty_neighbours(
    content: list[dict[str, Any]], expected: str
) -> None:
    """A newline separates rendered text only from non-empty text, never from an empty block."""
    result = _convert_user_blocks_to_openai([{"type": "tool_result", "tool_use_id": "call_1", "content": content}])
    assert result[0]["content"] == expected


def test_user_blocks_tool_result_tool_reference_and_browser_state_rendered_as_text() -> None:
    """Consecutive rendered blocks are separated by newlines; browser_state keeps only its data fields."""
    tabs = [{"id": "t1", "url": "https://example.com", "title": "Example", "active": True}]
    changes = [{"type": "tab_opened", "tab_id": "t1"}]
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "tool_reference", "tool_name": "get_weather"},
                    {"type": "browser_state", "tabs": tabs, "state_changes": changes, "cache_control": None},
                    {"type": "browser_state", "tabs": []},
                ],
            },
        ]
    )
    assert result[0]["content"] == "\n".join(
        [
            "Tool reference: get_weather",
            json.dumps({"tabs": tabs, "state_changes": changes}),
            json.dumps({"tabs": []}),
        ]
    )


def test_user_blocks_tool_result_is_error_false_leaves_content() -> None:
    """An explicit false is not an error marker."""
    result = _convert_user_blocks_to_openai(
        [
            {"type": "tool_result", "tool_use_id": "call_1", "is_error": False, "content": "ok"},
        ]
    )
    assert result == [{"role": "tool", "tool_call_id": "call_1", "content": "ok"}]


def test_user_blocks_tool_result_image_emitted_as_following_user_message() -> None:
    """An image in a tool result rides in a user message directly after the tool message."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "here it is:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc123"}},
                ],
            },
        ]
    )
    assert len(result) == 2
    assert result[0] == {"role": "tool", "tool_call_id": "call_1", "content": "here it is:"}
    assert result[1]["role"] == "user"
    assert result[1]["content"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}}]


def test_user_blocks_parallel_tool_results_keep_the_tool_run_contiguous() -> None:
    """Anthropic puts every parallel tool_result in one user turn, so the tool messages adjoin.

    OpenAI requires each tool message to follow the assistant tool_calls turn with nothing in
    between, so attachments wait until the run ends instead of landing after each result.
    """

    def shot(tool_use_id: str, label: str) -> dict[str, Any]:
        return {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": [
                {"type": "text", "text": label},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc123"}},
            ],
        }

    result = _convert_user_blocks_to_openai([shot("call_1", "one"), shot("call_2", "two")])
    assert [message["role"] for message in result] == ["tool", "tool", "user"]
    assert [message["content"] for message in result[:2]] == ["one", "two"]
    assert result[2]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
    ]


def test_user_blocks_held_attachments_lead_trailing_user_text() -> None:
    """An attachment belongs with the tool result, so it precedes the user's own text."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "shot"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc123"}},
                ],
            },
            {"type": "text", "text": "what is in it"},
        ]
    )
    assert [message["role"] for message in result] == ["tool", "user"]
    assert result[1]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
        {"type": "text", "text": "what is in it"},
    ]


def test_user_blocks_tool_result_image_url_source_emitted_as_url() -> None:
    """A url-sourced image in a tool result forwards the url rather than a data uri."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}},
                ],
            },
        ]
    )
    assert result[1]["content"] == [{"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}]


def test_user_blocks_tool_result_text_document_emitted_as_text_part() -> None:
    """A text-sourced document has no OpenAI file equivalent, so it becomes a text part."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "result text"},
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "DOCBODY"}},
                ],
            },
        ]
    )
    assert result[0]["content"] == "result text"
    assert result[1]["content"] == [{"type": "text", "text": "DOCBODY"}]


def test_user_blocks_tool_result_base64_document_emitted_as_file_part() -> None:
    """A base64 document becomes the OpenAI file part the Anthropic provider maps back."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": "cGRm"},
                    },
                ],
            },
        ]
    )
    assert result[1]["content"] == [
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,cGRm", "filename": "document.pdf"}}
    ]


def test_user_blocks_tool_result_url_document_emitted_as_file_part() -> None:
    """A url-sourced document forwards the url in the same file part shape."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "document", "source": {"type": "url", "url": "https://example.test/a.pdf"}},
                ],
            },
        ]
    )
    assert result[1]["content"] == [
        {"type": "file", "file": {"file_data": "https://example.test/a.pdf", "filename": "document.pdf"}}
    ]


def test_user_blocks_tool_result_unknown_block_type_dropped() -> None:
    """A tool result block that is neither text nor a known attachment adds no content part."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "kept"},
                    {"type": "mystery_block", "data": "x"},
                ],
            },
        ]
    )
    assert len(result) == 1
    assert result[0]["content"] == "kept"


def test_user_blocks_tool_result_attachment_keeps_conversation_order() -> None:
    """Text before a tool result still flushes first, and the attachment follows the tool message."""
    result = _convert_user_blocks_to_openai(
        [
            {"type": "text", "text": "before"},
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "shot"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc123"}},
                ],
            },
        ]
    )
    assert [message["role"] for message in result] == ["user", "tool", "user"]
    assert result[0]["content"] == [{"type": "text", "text": "before"}]


def test_output_config_bare_format_object_normalized_for_the_native_path() -> None:
    """The shared normalizer wraps the bare object so the native output_config nesting holds."""
    assert normalize_output_config({"type": "json_schema", "schema": {"type": "object"}}) == {
        "format": {"type": "json_schema", "schema": {"type": "object"}}
    }


def test_output_config_wrapper_preserved_by_normalizer() -> None:
    """An already-nested output_config keeps its siblings, such as effort."""
    output_config = {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert normalize_output_config(output_config) == output_config


def test_image_block_url_source_conversion() -> None:
    """A url-sourced image in plain user content forwards the url rather than a data uri."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}},
                ],
            }
        ],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    assert result["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="},
            {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "document.pdf"}},
            id="base64",
        ),
        pytest.param(
            {"type": "base64", "media_type": "text/csv", "data": "YSxi"},
            {"type": "file", "file": {"file_data": "data:text/csv;base64,YSxi"}},
            id="base64-non-pdf",
        ),
        pytest.param(
            {"type": "url", "url": "https://example.test/a.pdf"},
            {"type": "file", "file": {"file_data": "https://example.test/a.pdf", "filename": "document.pdf"}},
            id="url",
        ),
        pytest.param(
            {"type": "text", "media_type": "text/plain", "data": "DOCBODY"},
            {"type": "text", "text": "DOCBODY"},
            id="text",
        ),
    ],
)
def test_document_block_in_user_content_conversion(source: dict[str, Any], expected: dict[str, Any]) -> None:
    """A document in plain user content becomes the same OpenAI part as a document in a tool result."""
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "document", "source": source},
                    {"type": "text", "text": "Summarize this."},
                ],
            }
        ],
        max_tokens=1024,
    )
    result = messages_params_to_completion_params(params)
    assert result["messages"][0]["content"] == [expected, {"type": "text", "text": "Summarize this."}]


def test_document_block_in_user_content_without_payload_raises() -> None:
    """A document in plain user content with no payload is rejected, like one in a tool result."""
    with pytest.raises(InvalidRequestError, match="carries no data"):
        _convert_user_blocks_to_openai(
            [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf"}}]
        )


def test_assistant_blocks_multiple_thinking_blocks_emit_no_signature() -> None:
    """Interleaved thinking puts several blocks in one turn, and no signature signs the join.

    The text still concatenates the way multiple text blocks do, since that is what the
    backend reads. Emitting one of the signatures would pair it with text it does not cover,
    which Anthropic rejects on replay.
    """
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "first ", "signature": "sig-1"},
            {"type": "thinking", "thinking": "second", "signature": "sig-2"},
        ]
    )
    assert result[0]["reasoning_content"] == "first second"
    assert "extra_content" not in result[0]


def test_user_blocks_tool_result_content_source_document_flattened_to_text() -> None:
    """A content-source document carries text already, so it becomes a text part."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "content",
                            "content": [{"type": "text", "text": "page one"}, {"type": "text", "text": " page two"}],
                        },
                    },
                ],
            },
        ]
    )
    assert result[1]["content"] == [{"type": "text", "text": "page one page two"}]


def test_user_blocks_tool_result_string_content_source_document() -> None:
    """The content source also accepts a bare string."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "document", "source": {"type": "content", "content": "inline body"}},
                ],
            },
        ]
    )
    assert result[1]["content"] == [{"type": "text", "text": "inline body"}]


def test_user_blocks_tool_result_content_source_without_blocks_is_empty_text() -> None:
    """A content source of an unexpected type flattens to empty rather than raising."""
    result = _convert_user_blocks_to_openai(
        [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "document", "source": {"type": "content", "content": 42}},
                ],
            },
        ]
    )
    assert result[1]["content"] == [{"type": "text", "text": ""}]


def test_user_blocks_tool_result_document_without_payload_raises() -> None:
    """A document source with no data and no url is rejected, not sent as an empty attachment."""
    with pytest.raises(InvalidRequestError, match="carries no payload"):
        _convert_user_blocks_to_openai(
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": [
                        {"type": "document", "source": {"type": "unknown_source"}},
                    ],
                },
            ]
        )


def test_output_config_non_object_format_raises() -> None:
    """A format key that is not the object it has to be is rejected, not re-nested."""
    with pytest.raises(InvalidRequestError, match="non-object format value"):
        normalize_output_config({"format": "json_schema", "schema": {"type": "object"}})


def test_user_blocks_image_without_payload_raises() -> None:
    """An image source with neither data nor a url is rejected, like the document converter."""
    with pytest.raises(InvalidRequestError, match="carries no payload"):
        _convert_user_blocks_to_openai([{"type": "image", "source": {"type": "unknown_source"}}])


def test_user_blocks_base64_image_without_data_raises() -> None:
    """An empty base64 payload would build a data uri with nothing in it."""
    with pytest.raises(InvalidRequestError, match="carries no data"):
        _convert_user_blocks_to_openai([{"type": "image", "source": {"type": "base64", "media_type": "image/png"}}])


def test_output_config_without_format_passes_through_untouched() -> None:
    """Every output_config field is optional, so an effort-only config is a valid request."""
    assert normalize_output_config({"effort": "high"}) == {"effort": "high"}


def test_output_config_empty_dict_passes_through_untouched() -> None:
    """A config naming nothing has no shape to correct; the bridge is what rejects it."""
    assert normalize_output_config({}) == {}


def test_output_config_bare_type_without_schema_is_still_wrapped() -> None:
    """A format object naming json_schema is wrapped even when its schema is missing."""
    assert normalize_output_config({"type": "json_schema"}) == {"format": {"type": "json_schema"}}


def test_output_format_effort_only_sets_reasoning_effort_and_no_response_format() -> None:
    """An effort-only config asks for no structured output, only a reasoning level."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"effort": "high"},
    )
    result = messages_params_to_completion_params(params)
    assert "response_format" not in result
    assert result["reasoning_effort"] == "high"


def test_output_format_effort_beside_a_schema_sets_both() -> None:
    """effort and format are independent: the schema becomes response_format, effort reasoning_effort."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"effort": "max", "format": {"type": "json_schema", "schema": {"type": "object"}}},
    )
    result = messages_params_to_completion_params(params)
    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "structured_output", "schema": {"type": "object"}},
    }
    assert result["reasoning_effort"] == "max"


@pytest.mark.parametrize(
    ("thinking", "expected"),
    [
        ({"type": "enabled", "budget_tokens": 1024}, "low"),
        ({"type": "adaptive"}, "low"),
        ({"type": "disabled"}, "none"),
    ],
)
def test_output_format_effort_against_thinking(thinking: dict[str, Any], expected: str) -> None:
    """effort is the explicit level and beats a budget; thinking disabled still turns reasoning off."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=4096,
        thinking=thinking,
        output_format={"effort": "low"},
    )
    assert messages_params_to_completion_params(params)["reasoning_effort"] == expected


@pytest.mark.parametrize("effort", ["extreme", "none", "minimal", "auto"])
def test_output_format_effort_outside_anthropic_levels_raises(effort: str) -> None:
    """Only Anthropic's levels are accepted, even where reasoning_effort would take the value."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"effort": effort},
    )
    with pytest.raises(InvalidRequestError, match=repr(effort)):
        messages_params_to_completion_params(params)


def test_output_format_naming_a_format_without_a_schema_raises() -> None:
    """Naming a format is asking for structured output, which needs a schema to translate."""
    params = MessagesParams(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        output_format={"format": {"type": "json_schema"}},
    )
    with pytest.raises(InvalidRequestError, match="carries no JSON schema"):
        messages_params_to_completion_params(params)


def test_thinking_signature_round_trip_reads_wire_reasoning_content() -> None:
    """A message carrying only the wire spelling still rebuilds the whole thinking block."""
    pytest.importorskip("anthropic")
    from any_llm.providers.anthropic.utils import _extract_reasoning_text

    assert _extract_reasoning_text({"reasoning_content": "considering"}) == "considering"


def test_normalized_reasoning_wins_over_the_wire_spelling() -> None:
    """The normalized field is the one any_llm populates, so it is read first."""
    pytest.importorskip("anthropic")
    from any_llm.providers.anthropic.utils import _extract_reasoning_text

    message = {"reasoning": {"content": "normalized"}, "reasoning_content": "wire"}
    assert _extract_reasoning_text(message) == "normalized"


def test_user_blocks_base64_document_without_data_raises() -> None:
    """An empty base64 payload would build a data uri with nothing in it, like the image case."""
    with pytest.raises(InvalidRequestError, match="carries no data"):
        _convert_user_blocks_to_openai(
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf"}}],
                },
            ]
        )


def test_assistant_blocks_redacted_thinking_is_dropped() -> None:
    """redacted_thinking carries no text to join and has no wire field, so it is left out."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "redacted_thinking", "data": "encrypted"},
            {"type": "text", "text": "answer"},
        ]
    )
    assert result[0]["content"] == "answer"
    assert "reasoning_content" not in result[0]
    assert "extra_content" not in result[0]


_GEMINI_SIGNATURE = {"google": {"thought_signature": "c2ln"}}
_CODE_EXECUTION_ITEMS = [
    {"type": "executable_code", "id": "exec_1", "language": "PYTHON", "code": "print(1)"},
    {"type": "code_execution_result", "id": "exec_1", "outcome": "OUTCOME_OK", "output": "1\n"},
    {"type": "executable_code", "id": "exec_2", "language": "PYTHON", "code": "1/0"},
    {"type": "code_execution_result", "id": "exec_2", "outcome": "OUTCOME_FAILED", "output": "ZeroDivisionError"},
]


def _block_event_indexes(events: Sequence[object]) -> list[tuple[str, int]]:
    """Return the ``(type, index)`` of each content block event, skipping ``message_start``."""
    return [
        (e.type, e.index)
        for e in events
        if isinstance(e, ContentBlockStartEvent | ContentBlockDeltaEvent | ContentBlockStopEvent)
    ]


def _gemini_completion(message: ChatCompletionMessage, finish_reason: Literal["stop", "tool_calls"]) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-gemini",
        model="gemini-3-pro",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason=finish_reason, message=message)],
    )


def _gemini_chunk(delta: ChoiceDelta) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chunk",
        model="gemini-3-pro",
        created=0,
        object="chat.completion.chunk",
        choices=[ChunkChoice(index=0, delta=delta, finish_reason=None)],
    )


def test_response_tool_use_blocks_carry_tool_call_extra_content() -> None:
    """Gemini signs only the first of parallel calls, so only that block carries extra_content."""
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_a",
                type="function",
                function=Function(name="get_weather", arguments='{"city": "Paris"}'),
                extra_content=_GEMINI_SIGNATURE,
            ),
            ChatCompletionMessageFunctionToolCall(
                id="call_b", type="function", function=Function(name="get_time", arguments="{}")
            ),
        ],
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "tool_calls"))

    dumped = [block.model_dump(exclude_none=True) for block in result.content]
    assert [block["type"] for block in dumped] == ["tool_use", "tool_use"]
    assert dumped[0]["extra_content"] == _GEMINI_SIGNATURE
    assert "extra_content" not in dumped[1]


def test_response_text_block_carries_message_thought_signature() -> None:
    message = ChatCompletionMessage(role="assistant", content="Hello", extra_content=_GEMINI_SIGNATURE)
    result = chat_completion_to_message_response(_gemini_completion(message, "stop"))

    assert len(result.content) == 1
    assert result.content[0].model_dump(exclude_none=True) == {
        "type": "text",
        "text": "Hello",
        "extra_content": _GEMINI_SIGNATURE,
    }


def test_response_thought_signature_does_not_add_a_text_block() -> None:
    """A signature with no text to sit on is dropped rather than carried by a fabricated block."""
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        extra_content=_GEMINI_SIGNATURE,
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_a", type="function", function=Function(name="get_time", arguments="{}")
            )
        ],
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "tool_calls"))

    assert [block.type for block in result.content] == ["tool_use"]


def test_response_thought_signature_rides_the_empty_fallback_text_block() -> None:
    message = ChatCompletionMessage(role="assistant", content=None, extra_content=_GEMINI_SIGNATURE)
    result = chat_completion_to_message_response(_gemini_completion(message, "stop"))

    assert len(result.content) == 1
    assert result.content[0].model_dump(exclude_none=True) == {
        "type": "text",
        "text": "",
        "extra_content": _GEMINI_SIGNATURE,
    }


def test_response_code_execution_items_become_server_tool_blocks_before_text() -> None:
    message = ChatCompletionMessage(
        role="assistant",
        content="Done",
        reasoning=Reasoning(content="thinking"),
        extra_content={"google": {"code_execution": _CODE_EXECUTION_ITEMS, "thought_signature": "c2ln"}},
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_a", type="function", function=Function(name="get_time", arguments="{}")
            )
        ],
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "tool_calls"))

    assert [block.type for block in result.content] == [
        "thinking",
        "server_tool_use",
        "code_execution_tool_result",
        "server_tool_use",
        "code_execution_tool_result",
        "text",
        "tool_use",
    ]
    code = result.content[1]
    assert isinstance(code, ServerToolUseBlock)
    assert (code.id, code.name, code.input) == ("exec_1", "code_execution", {"code": "print(1)", "language": "PYTHON"})
    ok = result.content[2]
    assert isinstance(ok, CodeExecutionToolResultBlock)
    assert ok.tool_use_id == "exec_1"
    assert ok.content.model_dump() == {
        "type": "code_execution_result",
        "stdout": "1\n",
        "stderr": "",
        "return_code": 0,
        "content": [],
    }
    failed = result.content[4]
    assert isinstance(failed, CodeExecutionToolResultBlock)
    assert failed.content.model_dump() == {
        "type": "code_execution_result",
        "stdout": "",
        "stderr": "ZeroDivisionError",
        "return_code": 1,
        "content": [],
    }
    assert result.content[5].model_dump(exclude_none=True)["extra_content"] == _GEMINI_SIGNATURE


def test_response_code_execution_skips_malformed_items() -> None:
    message = ChatCompletionMessage(
        role="assistant",
        content="Done",
        extra_content={"google": {"code_execution": ["not a dict", {"type": "unknown", "id": "x"}]}},
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "stop"))

    assert [block.type for block in result.content] == ["text"]


def test_response_code_execution_ignores_non_list_value() -> None:
    message = ChatCompletionMessage(
        role="assistant", content="Done", extra_content={"google": {"code_execution": "nope"}}
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "stop"))

    assert [block.type for block in result.content] == ["text"]


def test_streaming_tool_use_start_carries_extra_content_of_opening_fragment() -> None:
    state = StreamingState()
    chunk = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0,
            id="call_a",
            function=ChoiceDeltaToolCallFunction(name="get_weather", arguments=""),
            extra_content=_GEMINI_SIGNATURE,
        ),
        ChoiceDeltaToolCall(index=1, id="call_b", function=ChoiceDeltaToolCallFunction(name="get_time", arguments="")),
    )
    starts = [
        e for e in chat_completion_chunk_to_message_stream_events(chunk, state) if e.type == "content_block_start"
    ]

    assert len(starts) == 2
    assert starts[0].content_block.model_dump(exclude_none=True)["extra_content"] == _GEMINI_SIGNATURE
    assert "extra_content" not in starts[1].content_block.model_dump(exclude_none=True)


def test_streaming_code_execution_items_become_complete_blocks() -> None:
    """Each block opens with its full payload on the start event and closes at once, with no deltas.

    The result is held back until the next delta that brings something else, so it lands on the
    index after the code even though the text that flushes it arrives a chunk later.
    """
    state = StreamingState()
    chat_completion_chunk_to_message_stream_events(_gemini_chunk(ChoiceDelta(content="Let me run it. ")), state)

    events = chat_completion_chunk_to_message_stream_events(
        _gemini_chunk(ChoiceDelta(extra_content={"google": {"code_execution": _CODE_EXECUTION_ITEMS[:2]}})), state
    )

    assert _block_event_indexes(events) == [
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_stop", 1),
    ]
    code_start = events[1]
    assert isinstance(code_start, ContentBlockStartEvent)
    assert isinstance(code_start.content_block, ServerToolUseBlock)
    assert code_start.content_block.input == {"code": "print(1)", "language": "PYTHON"}

    text_events = chat_completion_chunk_to_message_stream_events(_gemini_chunk(ChoiceDelta(content="1")), state)
    assert _block_event_indexes(text_events) == [
        ("content_block_start", 2),
        ("content_block_stop", 2),
        ("content_block_start", 3),
        ("content_block_delta", 3),
    ]
    result_start = text_events[0]
    assert isinstance(result_start, ContentBlockStartEvent)
    assert isinstance(result_start.content_block, CodeExecutionToolResultBlock)
    assert result_start.content_block.content.model_dump()["stdout"] == "1\n"
    assert "inline_outputs" not in result_start.content_block.content.model_dump()


def _code_execution_chunk(*items: dict[str, Any], finish: bool = False) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chunk",
        model="gemini-3-pro",
        created=0,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(extra_content={"google": {"code_execution": list(items)}}),
                finish_reason="stop" if finish else None,
            )
        ],
    )


_PNG_OUTPUT = {"type": "code_execution_output", "id": "exec_1", "mime_type": "image/png", "data": "iVBO"}


def test_streaming_code_execution_result_folds_outputs_from_later_chunks() -> None:
    state = StreamingState()
    events = chat_completion_chunk_to_message_stream_events(_code_execution_chunk(*_CODE_EXECUTION_ITEMS[:2]), state)
    events += chat_completion_chunk_to_message_stream_events(_code_execution_chunk(_PNG_OUTPUT), state)
    events += chat_completion_chunk_to_message_stream_events(
        _code_execution_chunk({**_PNG_OUTPUT, "id": "unknown", "mime_type": "text/csv", "data": "YSxi"}), state
    )
    events += chat_completion_chunk_to_message_stream_events(_code_execution_chunk(finish=True), state)

    assert _block_event_indexes(events) == [
        ("content_block_start", 0),
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_stop", 1),
    ]
    result_start = events[-2]
    assert isinstance(result_start, ContentBlockStartEvent)
    assert result_start.content_block.model_dump()["content"]["inline_outputs"] == [
        {"mime_type": "image/png", "data": "iVBO"},
        {"mime_type": "text/csv", "data": "YSxi"},
    ]
    assert close_open_blocks(state) == []


def test_streaming_code_execution_result_flushed_by_next_code_item() -> None:
    """A second code item emits the held result first; an output for that emitted result is dropped."""
    state = StreamingState()
    chat_completion_chunk_to_message_stream_events(_code_execution_chunk(*_CODE_EXECUTION_ITEMS[:2]), state)
    events = chat_completion_chunk_to_message_stream_events(
        _code_execution_chunk(*_CODE_EXECUTION_ITEMS[2:], _PNG_OUTPUT), state
    )

    assert _block_event_indexes(events) == [
        ("content_block_start", 1),
        ("content_block_stop", 1),
        ("content_block_start", 2),
        ("content_block_stop", 2),
    ]
    assert isinstance(events[0], ContentBlockStartEvent)
    assert events[0].content_block.model_dump()["tool_use_id"] == "exec_1"

    closing = close_open_blocks(state)
    assert _block_event_indexes(closing) == [("content_block_start", 3), ("content_block_stop", 3)]
    held = closing[0]
    assert isinstance(held, ContentBlockStartEvent)
    assert held.content_block.model_dump()["tool_use_id"] == "exec_2"
    assert "inline_outputs" not in held.content_block.model_dump()["content"]


def test_streaming_code_execution_output_without_result_and_unknown_items_are_dropped() -> None:
    state = StreamingState()
    events = chat_completion_chunk_to_message_stream_events(
        _code_execution_chunk(_PNG_OUTPUT, {"type": "unknown", "id": "x"}), state
    )

    assert [e.type for e in events] == ["message_start"]
    assert close_open_blocks(state) == []


def test_streaming_close_open_blocks_stops_open_block_before_held_result() -> None:
    state = StreamingState()
    chat_completion_chunk_to_message_stream_events(_code_execution_chunk(_CODE_EXECUTION_ITEMS[1]), state)
    state.current_block_index += 1
    state.current_block_type = "text"

    closing = close_open_blocks(state)

    assert _block_event_indexes(closing) == [
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_stop", 1),
    ]


def test_response_code_execution_outputs_fold_into_matching_or_last_result() -> None:
    items = [
        *_CODE_EXECUTION_ITEMS,
        _PNG_OUTPUT,
        {"type": "code_execution_output", "id": "orphan", "mime_type": "text/plain", "data": "eA=="},
    ]
    message = ChatCompletionMessage(
        role="assistant", content="Done", extra_content={"google": {"code_execution": items}}
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "stop"))

    first, last = result.content[1], result.content[3]
    assert isinstance(first, CodeExecutionToolResultBlock)
    assert isinstance(last, CodeExecutionToolResultBlock)
    assert first.model_dump()["content"]["inline_outputs"] == [{"mime_type": "image/png", "data": "iVBO"}]
    assert last.model_dump()["content"]["inline_outputs"] == [{"mime_type": "text/plain", "data": "eA=="}]


def test_response_code_execution_output_without_result_is_dropped() -> None:
    message = ChatCompletionMessage(
        role="assistant",
        content="Done",
        extra_content={"google": {"code_execution": [_CODE_EXECUTION_ITEMS[0], _PNG_OUTPUT]}},
    )
    result = chat_completion_to_message_response(_gemini_completion(message, "stop"))

    assert [block.type for block in result.content] == ["server_tool_use", "text"]


def test_request_code_execution_drops_produced_files() -> None:
    """Neither inline_outputs nor file_id blocks, nor code_execution in a text block, are replayed."""
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "server_tool_use", "id": "exec_1", "name": "code_execution", "input": {"code": "plot()"}},
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "exec_1",
                "content": {
                    "type": "code_execution_result",
                    "stdout": "",
                    "stderr": "",
                    "return_code": 0,
                    "content": [{"type": "code_execution_output", "file_id": "file_1"}],
                    "inline_outputs": [{"mime_type": "image/png", "data": "iVBO"}],
                },
            },
            {"type": "text", "text": "Done", "extra_content": {"google": {"code_execution": [_PNG_OUTPUT]}}},
        ]
    )

    assert result[0]["extra_content"] == {
        "google": {
            "code_execution": [
                {"type": "executable_code", "id": "exec_1", "language": "PYTHON", "code": "plot()"},
                {"type": "code_execution_result", "id": "exec_1", "outcome": "OUTCOME_OK", "output": ""},
            ]
        }
    }


def test_request_tool_use_extra_content_becomes_tool_call_extra_content() -> None:
    result = _convert_assistant_blocks_to_openai(
        [
            {
                "type": "tool_use",
                "id": "call_a",
                "name": "get_weather",
                "input": {},
                "extra_content": _GEMINI_SIGNATURE,
            },
            {"type": "tool_use", "id": "call_b", "name": "get_time", "input": {}},
        ]
    )

    tool_calls = result[0]["tool_calls"]
    assert tool_calls[0]["extra_content"] == _GEMINI_SIGNATURE
    assert "extra_content" not in tool_calls[1]
    assert "extra_content" not in result[0]


def test_request_text_extra_content_merges_beside_anthropic_signature() -> None:
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "thinking", "thinking": "hmm", "signature": "anthropic-sig"},
            {"type": "text", "text": "Hello", "extra_content": {**_GEMINI_SIGNATURE, "other": {"x": 1}}},
        ]
    )

    assert result[0]["extra_content"] == {
        "anthropic": {"signature": "anthropic-sig"},
        "google": {"thought_signature": "c2ln"},
    }


def test_request_code_execution_blocks_become_google_items_in_block_order() -> None:
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "server_tool_use", "id": "exec_1", "name": "code_execution", "input": {"code": "print(1)"}},
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "exec_1",
                "content": {
                    "type": "code_execution_result",
                    "stdout": "1\n",
                    "stderr": "",
                    "return_code": 0,
                    "content": [],
                },
            },
            {
                "type": "server_tool_use",
                "id": "exec_2",
                "name": "code_execution",
                "input": {"code": "x", "language": "PYTHON"},
            },
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "exec_2",
                "content": {
                    "type": "code_execution_result",
                    "stdout": "partial ",
                    "stderr": "boom",
                    "return_code": 2,
                    "content": [],
                },
            },
            {"type": "server_tool_use", "id": "exec_3", "name": "code_execution", "input": {"code": "y"}},
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "exec_3",
                "content": {"type": "code_execution_tool_result_error", "error_code": "execution_time_exceeded"},
            },
            {"type": "text", "text": "Done", "extra_content": _GEMINI_SIGNATURE},
        ]
    )

    assert result[0]["content"] == "Done"
    assert result[0]["extra_content"] == {
        "google": {
            "thought_signature": "c2ln",
            "code_execution": [
                {"type": "executable_code", "id": "exec_1", "language": "PYTHON", "code": "print(1)"},
                {"type": "code_execution_result", "id": "exec_1", "outcome": "OUTCOME_OK", "output": "1\n"},
                {"type": "executable_code", "id": "exec_2", "language": "PYTHON", "code": "x"},
                {
                    "type": "code_execution_result",
                    "id": "exec_2",
                    "outcome": "OUTCOME_FAILED",
                    "output": "partial boom",
                },
                {"type": "executable_code", "id": "exec_3", "language": "PYTHON", "code": "y"},
                {
                    "type": "code_execution_result",
                    "id": "exec_3",
                    "outcome": "OUTCOME_FAILED",
                    "output": "execution_time_exceeded",
                },
            ],
        }
    }


def test_request_other_server_tool_blocks_are_dropped() -> None:
    result = _convert_assistant_blocks_to_openai(
        [
            {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "q"}},
            {"type": "server_tool_use", "id": "srv_2", "name": "code_execution", "input": "not a dict"},
            {"type": "code_execution_tool_result", "tool_use_id": "srv_2", "content": None},
        ]
    )

    assert result[0]["extra_content"] == {
        "google": {
            "code_execution": [
                {"type": "executable_code", "id": "srv_2", "language": "PYTHON", "code": ""},
                {"type": "code_execution_result", "id": "srv_2", "outcome": "OUTCOME_FAILED", "output": ""},
            ]
        }
    }


@pytest.mark.parametrize("text", ["99", None])
def test_replay_response_content_with_tool_use(text: str | None) -> None:
    message = ChatCompletionMessage(
        role="assistant",
        content=text,
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_a",
                type="function",
                function=Function(name="lookup", arguments='{"code":"0099","count":0}'),
            )
        ],
    )
    response = chat_completion_to_message_response(_gemini_completion(message, "tool_calls"))
    params = MessagesParams(
        model=response.model,
        max_tokens=64,
        messages=[
            {"role": "user", "content": "Look up 0099"},
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_a", "content": "42"}]},
        ],
    )
    original = params.model_copy(deep=True)

    replayed = messages_params_to_completion_params(params)["messages"]

    assert replayed[1]["content"] == text
    call = replayed[1]["tool_calls"][0]
    assert call["id"] == "call_a"
    assert call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"]) == {"code": "0099", "count": 0}
    assert replayed[2] == {"role": "tool", "tool_call_id": "call_a", "content": "42"}
    assert params == original


def test_response_round_trips_through_request_conversion() -> None:
    message = ChatCompletionMessage(
        role="assistant",
        content="Done",
        extra_content={"google": {"code_execution": _CODE_EXECUTION_ITEMS, "thought_signature": "c2ln"}},
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_a",
                type="function",
                function=Function(name="get_time", arguments="{}"),
                extra_content=_GEMINI_SIGNATURE,
            )
        ],
    )
    response = chat_completion_to_message_response(_gemini_completion(message, "tool_calls"))
    blocks = [block.model_dump(exclude_none=True) for block in response.content]

    replayed = _convert_assistant_blocks_to_openai(blocks)[0]

    assert replayed["extra_content"] == message.extra_content
    assert replayed["tool_calls"][0]["extra_content"] == _GEMINI_SIGNATURE


def test_native_tools_pass_through_while_anthropic_tools_convert() -> None:
    native: list[dict[str, Any]] = [{"google_search": {}}, {"code_execution": {}}, {"url_context": {}}]
    server_tool = {"type": "web_search_20250305", "name": "web_search"}
    function_tool = {"name": "get_time", "description": "Time", "input_schema": {"type": "object"}}

    result = _convert_tools_to_openai([*native, server_tool, function_tool])

    assert result[:3] == native
    assert result[3] == {
        "type": "function",
        "function": {"name": "web_search", "description": "", "parameters": {}},
    }
    assert result[4] == {
        "type": "function",
        "function": {"name": "get_time", "description": "Time", "parameters": {"type": "object"}},
    }


def test_prepare_blocks_for_native_messages_copies_only_what_it_changes() -> None:
    signed_block = {"type": "text", "text": "Hello", "extra_content": _GEMINI_SIGNATURE}
    plain_message = {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
    string_message = {"role": "user", "content": "Hi"}
    signed_message = {"role": "assistant", "content": [signed_block, "raw"]}
    messages: list[dict[str, Any]] = [plain_message, string_message, signed_message]

    result = prepare_blocks_for_native_messages(messages)

    assert result[0] is plain_message
    assert result[1] is string_message
    assert result[2] == {"role": "assistant", "content": [{"type": "text", "text": "Hello"}, "raw"]}
    assert signed_block["extra_content"] == _GEMINI_SIGNATURE
    assert signed_message["content"][0] is signed_block


_FOREIGN_CODE_USE = {
    "type": "server_tool_use",
    "id": "exec_1",
    "name": "code_execution",
    "input": {"code": "print(1)", "language": "PYTHON"},
}
_FOREIGN_CODE_RESULT = {
    "type": "code_execution_tool_result",
    "tool_use_id": "exec_1",
    "content": {"type": "code_execution_result", "stdout": "1\n", "stderr": "warn", "return_code": 0, "content": []},
}


def test_prepare_blocks_for_native_messages_renders_foreign_code_execution_pair_as_text() -> None:
    message = {
        "role": "assistant",
        "content": [_FOREIGN_CODE_RESULT, _FOREIGN_CODE_USE, {"type": "text", "text": "Done"}],
    }

    result = prepare_blocks_for_native_messages([message])

    assert result[0]["content"] == [
        {"type": "text", "text": "Code execution (python):\n```python\nprint(1)\n```\nOutput:\n1\nwarn"},
        {"type": "text", "text": "Done"},
    ]
    assert message["content"][0] is _FOREIGN_CODE_RESULT


def test_prepare_blocks_for_native_messages_renders_orphans_without_the_missing_half() -> None:
    orphan_use = {"type": "server_tool_use", "id": "exec_9", "name": "code_execution", "input": "not a dict"}
    orphan_result = {"type": "code_execution_tool_result", "tool_use_id": "exec_8", "content": None}

    result = prepare_blocks_for_native_messages([{"role": "assistant", "content": [orphan_use, orphan_result]}])

    assert result[0]["content"] == [
        {"type": "text", "text": "Code execution (python):\n```python\n\n```"},
        {"type": "text", "text": "Output:\n"},
    ]


def test_prepare_blocks_for_native_messages_renders_error_result() -> None:
    error_result = {
        "type": "code_execution_tool_result",
        "tool_use_id": "exec_1",
        "content": {"type": "code_execution_tool_result_error", "error_code": "execution_time_exceeded"},
    }

    result = prepare_blocks_for_native_messages([{"role": "assistant", "content": [_FOREIGN_CODE_USE, error_result]}])

    assert result[0]["content"] == [
        {
            "type": "text",
            "text": "Code execution (python):\n```python\nprint(1)\n```\nOutput:\nError: execution_time_exceeded",
        }
    ]


def test_prepare_blocks_for_native_messages_keeps_anthropic_server_tool_blocks() -> None:
    message = {
        "role": "assistant",
        "content": [
            {**_FOREIGN_CODE_USE, "id": "srvtoolu_1"},
            {**_FOREIGN_CODE_RESULT, "tool_use_id": "srvtoolu_1"},
            {"type": "server_tool_use", "id": "exec_2", "name": "web_search", "input": {}},
        ],
    }

    assert prepare_blocks_for_native_messages([message])[0] is message


def _bridged_messages(**kwargs: Any) -> list[dict[str, Any]]:
    params = MessagesParams(model="gemini-2.5-flash", max_tokens=64, **kwargs)
    messages: list[dict[str, Any]] = messages_params_to_completion_params(params, cache_breakpoints=True)["messages"]
    return messages


def test_cache_breakpoints_on_system_blocks_ride_the_side_channel_of_a_flat_system_message() -> None:
    messages = _bridged_messages(
        system=[
            {"type": "text", "text": "Part one. "},
            {"type": "text", "text": "Part two.", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        ],
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert messages[0] == {
        "role": "system",
        "content": "Part one. Part two.",
        "extra_content": {"cache_control": {"type": "ephemeral", "ttl": "1h"}},
    }
    assert "extra_content" not in messages[1]


def test_cache_breakpoints_on_user_and_tool_result_blocks_mark_the_messages_holding_them() -> None:
    messages = _bridged_messages(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Doc", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "out",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "Next"},
                ],
            },
        ],
    )

    assert messages[0]["extra_content"] == {"cache_control": {"type": "ephemeral"}}
    assert messages[0]["content"] == [{"type": "text", "text": "Doc"}]
    assert "extra_content" not in messages[1]
    assert messages[2]["role"] == "tool"
    assert messages[2]["extra_content"] == {"cache_control": {"type": "ephemeral"}}
    assert "extra_content" not in messages[3]


def test_cache_breakpoint_nested_in_tool_result_content_marks_the_tool_message() -> None:
    messages = _bridged_messages(
        messages=[
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Before", "cache_control": {"type": "ephemeral", "ttl": "5m"}},
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [{"type": "text", "text": "out", "cache_control": {"type": "ephemeral"}}],
                    },
                ],
            },
        ],
    )

    assert messages[1] == {
        "role": "user",
        "content": [{"type": "text", "text": "Before"}],
        "extra_content": {"cache_control": {"type": "ephemeral", "ttl": "5m"}},
    }
    assert messages[2]["extra_content"] == {"cache_control": {"type": "ephemeral"}}


def test_cache_breakpoint_on_an_assistant_block_sits_beside_its_google_state() -> None:
    messages = _bridged_messages(
        messages=[
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Hello",
                        "extra_content": {"google": {"thought_signature": "sig"}},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
    )

    assert messages[1]["extra_content"] == {
        "google": {"thought_signature": "sig"},
        "cache_control": {"type": "ephemeral"},
    }


def test_top_level_cache_control_marks_the_last_message_and_keeps_the_longest_ttl() -> None:
    messages = _bridged_messages(
        messages=[
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Reply"},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Last", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            },
        ],
        cache_control={"type": "ephemeral"},
    )

    assert "extra_content" not in messages[0]
    assert "extra_content" not in messages[1]
    assert messages[2]["extra_content"] == {"cache_control": {"type": "ephemeral", "ttl": "1h"}}


def test_cache_breakpoints_stay_out_of_the_conversion_unless_asked_for() -> None:
    params = MessagesParams(
        model="gpt-5.6",
        max_tokens=64,
        system=[{"type": "text", "text": "Sys", "cache_control": {"type": "ephemeral"}}],
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}]}
        ],
        cache_control={"type": "ephemeral"},
    )

    messages = messages_params_to_completion_params(params)["messages"]

    assert messages == [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
    ]


@pytest.mark.parametrize("separate_finish", [False, True])
@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"),
    [("tool_calls", "tool_use"), ("stop", "tool_use"), ("length", "max_tokens"), ("content_filter", "refusal")],
)
def test_streaming_tool_use_stop_reason(
    separate_finish: bool,
    finish_reason: Literal["tool_calls", "stop", "length", "content_filter"],
    stop_reason: str,
) -> None:
    state = StreamingState()
    chunk = _tool_calls_chunk(
        ChoiceDeltaToolCall(
            index=0,
            id="call_weather",
            type="function",
            function=ChoiceDeltaToolCallFunction(name="get_weather", arguments='{"city":"London"}'),
        )
    )
    if separate_finish:
        chat_completion_chunk_to_message_stream_events(chunk, state)
        # Tool blocks may already be closed when the terminal finish reason arrives.
        close_open_blocks(state)
        chunk.choices[0].delta = ChoiceDelta()
    chunk.choices[0].finish_reason = finish_reason
    chat_completion_chunk_to_message_stream_events(chunk, state)
    assert state.stop_reason == stop_reason


def test_streamed_thinking_is_signed_as_its_last_delta() -> None:
    """Anthropic clients replay an unsigned thinking block as text, so the bridge signs its own."""
    state = StreamingState()
    chunks = [
        _delta_chunk(ChoiceDelta(reasoning=Reasoning(content="Look it up first."))),
        _delta_chunk(ChoiceDelta(content="Paris is sunny.")),
    ]
    events = [e for chunk in chunks for e in chat_completion_chunk_to_message_stream_events(chunk, state)]
    events.extend(close_open_blocks(state))

    thinking = [e for e in events if getattr(e, "index", None) == 0]
    assert [e.type for e in thinking] == [
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
    ]
    signature = thinking[2]
    assert isinstance(signature, ContentBlockDeltaEvent)
    assert signature.delta == SignatureDelta(type="signature_delta", signature=BRIDGED_THINKING_SIGNATURE)
    assert not any(isinstance(e, ContentBlockDeltaEvent) and e.delta.type == "signature_delta" for e in events[4:])


def test_bridged_thinking_signatures_become_empty_signatures() -> None:
    signed = {"type": "thinking", "thinking": "Anthropic's own.", "signature": "EqQBCkgIARAB"}
    bridged = {"type": "thinking", "thinking": "Look it up first.", "signature": BRIDGED_THINKING_SIGNATURE}
    tool_use = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
    message = {"role": "assistant", "content": [bridged, tool_use]}
    untouched = {"role": "assistant", "content": [signed]}
    user = {"role": "user", "content": "Hi"}

    prepared = without_bridged_thinking_signatures([user, message, untouched])

    assert prepared[0] is user
    assert prepared[2] is untouched
    assert prepared[1]["content"][0] == {"type": "thinking", "thinking": "Look it up first.", "signature": ""}
    assert prepared[1]["content"][1] is tool_use
    assert bridged["signature"] == BRIDGED_THINKING_SIGNATURE


def test_bridged_thinking_signature_is_removed_from_a_replayed_response_block() -> None:
    """A caller can send ``response.content`` back as it is, so its blocks arrive as models."""
    bridged = ThinkingBlock(type="thinking", thinking="Look it up first.", signature=BRIDGED_THINKING_SIGNATURE)
    signed = ThinkingBlock(type="thinking", thinking="Anthropic's own.", signature="EqQBCkgIARAB")
    text = TextBlock(type="text", text="Sunny.")
    message = {"role": "assistant", "content": [bridged, signed, text]}

    prepared = without_bridged_thinking_signatures([message])

    assert prepared[0]["content"][0] == {"type": "thinking", "thinking": "Look it up first.", "signature": ""}
    assert prepared[0]["content"][1] is signed
    assert prepared[0]["content"][2] is text
    assert bridged.signature == BRIDGED_THINKING_SIGNATURE
