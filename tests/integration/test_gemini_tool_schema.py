import json
from typing import Any

import pytest

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.tools import callable_to_tool
from any_llm.types.completion import ChatCompletion, ChatCompletionMessageFunctionToolCall
from tests.constants import EXPECTED_PROVIDERS


def record_inventory(counts: dict[str, int], shelf_ids: set[int]) -> None:
    """Record how many of each item there are, and which shelves hold them.

    Args:
        counts: Number of units for each item name.
        shelf_ids: Identifiers of the shelves.

    """


_STRICT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "record_city",
        "description": "Record a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


async def _call_tool(
    provider: LLMProvider,
    model_map: dict[LLMProvider, str],
    client_config: dict[LLMProvider, dict[str, Any]],
    tool: dict[str, Any],
    prompt: str,
) -> dict[str, Any]:
    try:
        llm = AnyLLM.create(provider, **client_config.get(provider, {}))
        result = await llm.acompletion(
            model=model_map[provider],
            messages=[{"role": "user", "content": prompt}],
            tools=[tool],
            tool_choice="required",
        )
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip(f"{provider.value} credentials not provided, skipping")
    except Exception as exc:
        # Vertex AI with a project but no Application Default Credentials fails at the request.
        # Matched by name because google-auth is an optional dependency.
        if type(exc).__name__ != "DefaultCredentialsError" or provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip(f"{provider.value} has no default credentials, skipping")

    assert isinstance(result, ChatCompletion)
    tool_calls = result.choices[0].message.tool_calls
    assert tool_calls
    assert isinstance(tool_calls[0], ChatCompletionMessageFunctionToolCall)
    assert tool_calls[0].function.name == tool["function"]["name"]
    arguments: dict[str, Any] = json.loads(tool_calls[0].function.arguments)
    return arguments


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [LLMProvider.GEMINI, LLMProvider.VERTEXAI])
async def test_tool_with_dict_and_set_parameters(
    provider: LLMProvider,
    provider_model_map: dict[LLMProvider, str],
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    arguments = await _call_tool(
        provider,
        provider_model_map,
        provider_client_config,
        callable_to_tool(record_inventory),
        "Record this inventory: 3 apples and 5 pears, stored on shelves 1 and 2.",
    )

    assert arguments["counts"]
    assert all(isinstance(count, int) for count in arguments["counts"].values())
    # uniqueItems is only declared to the model, so duplicates are not asserted against.
    assert arguments["shelf_ids"]
    assert all(isinstance(shelf_id, int) for shelf_id in arguments["shelf_ids"])


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [LLMProvider.GEMINI, LLMProvider.VERTEXAI])
async def test_tool_with_top_level_additional_properties(
    provider: LLMProvider,
    provider_model_map: dict[LLMProvider, str],
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    arguments = await _call_tool(
        provider, provider_model_map, provider_client_config, _STRICT_TOOL, "Record the city Paris."
    )

    assert arguments["city"]
