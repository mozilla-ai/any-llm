import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import MissingApiKeyError
from tests.constants import EXPECTED_PROVIDERS

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("provider", [LLMProvider.MISTRAL]),
    # Mistral's own models send a whole call in one delta; models it hosts from other vendors
    # stream the id and name first and the arguments in fragments after them.
    pytest.mark.parametrize("model", ["deepseek-v4-1-flash-1017"]),
]


async def test_streamed_tool_call_from_a_hosted_model_keeps_its_arguments(
    provider: LLMProvider,
    model: str,
    provider_client_config: dict[LLMProvider, dict[str, Any]],
    tools: list[dict[str, Any]],
) -> None:
    try:
        llm = AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip(f"{provider.value} API key not provided, skipping")

    stream = await llm.acompletion(
        model=model,
        messages=[{"role": "user", "content": "What is the weather in Paris, France?"}],
        tools=tools,
        tool_choice="required",
        stream=True,
    )
    assert isinstance(stream, AsyncIterator)

    names: dict[int, list[str]] = {}
    arguments: dict[int, str] = {}
    async for chunk in stream:
        for choice in chunk.choices:
            for call in choice.delta.tool_calls or []:
                if call.function is None:
                    continue
                if call.function.name is not None:
                    names.setdefault(call.index, []).append(call.function.name)
                arguments[call.index] = arguments.get(call.index, "") + (call.function.arguments or "")

    assert arguments, "Expected the model to call get_weather"
    for index, args in arguments.items():
        assert names.get(index) == ["get_weather"]
        assert "location" in json.loads(args)
