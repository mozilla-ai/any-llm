"""A two-turn tool loop on models that providers host from another vendor, the way an agent runs it.

A provider's own models and the models it hosts from another vendor can stream and sign
differently: DeepSeek on Mistral streams a call's arguments in fragments that Mistral's own models
never send, and a bridged provider's reasoning comes back unsigned where Anthropic's is signed.
Each case streams a tool call or answers through Messages with reasoning on, then sends the turn
back as the next request would, so a converter that drops a fragment or a signature fails here.
"""

import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.types.messages import MessageResponse
from any_llm.utils.streaming import aaccumulate_chunks
from tests.constants import EXPECTED_PROVIDERS

if TYPE_CHECKING:
    from any_llm.types.completion import ChatCompletionMessage

HOSTED_MODELS = [
    (LLMProvider.DEEPINFRA, "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    (LLMProvider.FIREWORKS, "accounts/fireworks/models/deepseek-v4p1-flash-1017"),
    (LLMProvider.MISTRAL, "deepseek-v4-1-flash-1017"),
    (LLMProvider.NEBIUS, "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"),
    (LLMProvider.TOGETHER, "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
]

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize(("provider", "model"), HOSTED_MODELS, ids=[p.value for p, _ in HOSTED_MODELS]),
]

_QUESTION = "What is the weather in Paris, France? Use the tool."
_WEATHER = json.dumps({"location": "Paris, France", "temperature": "15C", "condition": "sunny"})


def _create(provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]) -> AnyLLM:
    try:
        return AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip(f"{provider.value} API key not provided, skipping")


async def test_streamed_chat_tool_loop(
    provider: LLMProvider,
    model: str,
    provider_client_config: dict[LLMProvider, dict[str, Any]],
    tools: list[dict[str, Any]],
) -> None:
    llm = _create(provider, provider_client_config)
    messages: list[dict[str, Any] | ChatCompletionMessage] = [{"role": "user", "content": _QUESTION}]

    stream = await llm.acompletion(
        model=model, messages=messages, tools=tools, tool_choice="required", reasoning_effort="high", stream=True
    )
    assert isinstance(stream, AsyncIterator)
    turn = (await aaccumulate_chunks(stream)).choices[0].message
    assert turn.reasoning is not None, "Expected the reasoning the request asked for"
    assert turn.reasoning.content
    assert turn.tool_calls, "Expected the model to call get_weather"
    call = turn.tool_calls[0]
    assert isinstance(call, ChatCompletionMessageFunctionToolCall)
    assert call.function.name == "get_weather"
    assert "location" in json.loads(call.function.arguments)

    messages += [turn, {"role": "tool", "tool_call_id": call.id, "content": _WEATHER}]
    stream = await llm.acompletion(model=model, messages=messages, tools=tools, reasoning_effort="high", stream=True)
    assert isinstance(stream, AsyncIterator)
    answer = (await aaccumulate_chunks(stream)).choices[0].message
    assert answer.content


async def test_messages_tool_loop_replays_its_thinking(
    provider: LLMProvider,
    model: str,
    provider_client_config: dict[LLMProvider, dict[str, Any]],
    tools: list[dict[str, Any]],
) -> None:
    llm = _create(provider, provider_client_config)
    anthropic_tools = [
        {
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "input_schema": t["function"]["parameters"],
        }
        for t in tools
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": _QUESTION}]
    # Above 16,384 tokens the bridge asks for high effort; at low effort DeepSeek often skips reasoning.
    thinking = {"type": "enabled", "budget_tokens": 20000}

    turn = await llm.amessages(
        model=model,
        messages=messages,
        tools=anthropic_tools,
        tool_choice={"type": "any"},
        thinking=thinking,
        max_tokens=32000,
    )
    assert isinstance(turn, MessageResponse)
    blocks = [block.model_dump(exclude_none=True) for block in turn.content]
    thinking_blocks = [block for block in blocks if block["type"] == "thinking"]
    assert thinking_blocks, "Expected the thinking the request asked for"
    # An Anthropic client replays an unsigned thinking block as text the model said.
    assert all(block["signature"] for block in thinking_blocks)
    tool_use = next(block for block in blocks if block["type"] == "tool_use")
    assert tool_use["name"] == "get_weather"
    assert "location" in tool_use["input"]

    messages += [
        {"role": "assistant", "content": blocks},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use["id"], "content": _WEATHER}]},
    ]
    answer = await llm.amessages(
        model=model, messages=messages, tools=anthropic_tools, thinking=thinking, max_tokens=32000
    )
    assert isinstance(answer, MessageResponse)
    assert any(block.type == "text" and block.text for block in answer.content)
