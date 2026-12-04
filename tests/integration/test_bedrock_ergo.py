import json
from typing import Any

import pytest
from pydantic import BaseModel

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError, UnsupportedParameterError
from any_llm.types.completion import ChatCompletion
from any_llm.types.messages import MessageResponse, TextBlock
from tests.constants import EXPECTED_PROVIDERS

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("provider", [LLMProvider.BEDROCK])]

ERGO_MODEL = "global.amazon.ergo-1.0"

ERGO_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}},
    "required": ["city", "temp_c"],
    "additionalProperties": False,
}
WEATHER_FORMAT = {"type": "json_schema", "json_schema": {"name": "weather", "schema": ERGO_SCHEMA}}
WEATHER_PROMPT = "Seattle is 12C and cloudy today."


class _Weather(BaseModel):
    city: str
    temp_c: float


class _Reading(BaseModel):
    temp_c: float


class _WeatherReport(BaseModel):
    city: str
    readings: list[_Reading]


class _Inventory(BaseModel):
    counts: dict[str, int]


class _KeywordNames(BaseModel):
    additionalProperties: str  # noqa: N815 - the point of the test is a field named like a keyword
    properties: str


def _client(provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]) -> AnyLLM:
    try:
        return AnyLLM.create(provider, **provider_client_config.get(provider, {}))
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Bedrock credentials missing")


async def test_ergo_takes_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 2 + 2? Answer with the number only."}],
        reasoning_effort="low",
        max_tokens=8192,
    )

    assert isinstance(result, ChatCompletion)
    assert "4" in (result.choices[0].message.content or "")


async def test_ergo_streams_with_reasoning_effort(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    stream = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 2 + 2? Answer with the number only."}],
        reasoning_effort="low",
        max_tokens=8192,
        stream=True,
    )

    content = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])
    assert "4" in content


async def test_ergo_returns_its_reasoning_text(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Ergo hands its reasoning back encrypted unless a summary is asked for, so an effort asks for one."""
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 17 * 23? Think it through, then answer with the number."}],
        reasoning_effort="low",
        max_tokens=8192,
    )

    reasoning = result.choices[0].message.reasoning
    assert reasoning is not None
    assert reasoning.content


async def test_ergo_streams_its_reasoning_text(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    stream = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 17 * 23? Think it through, then answer with the number."}],
        reasoning_effort="low",
        max_tokens=8192,
        stream=True,
    )

    deltas = [chunk.choices[0].delta.reasoning async for chunk in stream if chunk.choices]
    assert "".join(delta.content for delta in deltas if delta)


async def test_ergo_takes_output_config_effort_through_the_messages_api(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """A Messages client asking for effort reaches Ergo as its own reasoning field."""
    response = await _client(provider, provider_client_config).amessages(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "What is 2 + 2? Answer with the number only."}],
        max_tokens=8192,
        output_format={"effort": "low"},
    )

    assert isinstance(response, MessageResponse)
    answer = "".join(block.text for block in response.content if isinstance(block, TextBlock))
    assert "4" in answer


async def test_ergo_answers_a_json_schema(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": WEATHER_PROMPT}],
        response_format=WEATHER_FORMAT,
        max_tokens=8192,
    )

    parsed = json.loads(result.choices[0].message.content or "")
    assert parsed["city"] == "Seattle"
    assert parsed["temp_c"] == 12


async def test_ergo_answers_a_pydantic_model(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Pydantic closes no object, so this is the schema the service refuses unless we close it."""
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": WEATHER_PROMPT}],
        response_format=_Weather,
        max_tokens=8192,
    )

    parsed = json.loads(result.choices[0].message.content or "")
    assert parsed["city"] == "Seattle"
    assert parsed["temp_c"] == 12


async def test_ergo_streams_a_json_schema(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """The format is native, so the JSON arrives as text rather than as forced-tool deltas."""
    stream = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": WEATHER_PROMPT}],
        response_format=WEATHER_FORMAT,
        max_tokens=8192,
        stream=True,
    )

    content = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])
    assert json.loads(content)["temp_c"] == 12


async def test_ergo_answers_a_json_schema_with_reasoning(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Structured output and reasoning are independent knobs, and Ergo takes both at once."""
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": WEATHER_PROMPT}],
        response_format=WEATHER_FORMAT,
        reasoning_effort="low",
        max_tokens=8192,
    )

    parsed = json.loads(result.choices[0].message.content or "")
    assert parsed["city"] == "Seattle"


async def test_ergo_refuses_an_effort_it_has_no_level_for(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Ergo has no "minimal" level, so the request is refused here rather than sent and rejected upstream."""
    with pytest.raises(UnsupportedParameterError, match="reasoning_effort 'minimal'"):
        await _client(provider, provider_client_config).acompletion(
            model=ERGO_MODEL,
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            reasoning_effort="minimal",
            max_tokens=8192,
        )


async def test_ergo_answers_a_nested_pydantic_model(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """A nested model arrives as ``$ref``/``$defs``, so the closure has to reach inside ``$defs``."""
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "Seattle was 12C this morning and 15C this afternoon."}],
        response_format=_WeatherReport,
        max_tokens=8192,
    )

    parsed = json.loads(result.choices[0].message.content or "")
    assert parsed["city"] == "Seattle"
    assert [reading["temp_c"] for reading in parsed["readings"]] == [12, 15]


async def test_ergo_streams_a_pydantic_model(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    stream = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": WEATHER_PROMPT}],
        response_format=_Weather,
        max_tokens=8192,
        stream=True,
    )

    content = "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices])
    assert json.loads(content)["temp_c"] == 12


async def test_ergo_refuses_a_map_shaped_pydantic_model(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """A ``dict`` field has no native form, so it is refused here rather than sent and rejected."""
    with pytest.raises(UnsupportedParameterError, match="additionalProperties"):
        await _client(provider, provider_client_config).acompletion(
            model=ERGO_MODEL,
            messages=[{"role": "user", "content": WEATHER_PROMPT}],
            response_format=_Inventory,
            max_tokens=8192,
        )


async def test_ergo_answers_fields_named_after_schema_keywords(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """A field named ``properties`` or ``additionalProperties`` must survive the schema walk untouched."""
    result = await _client(provider, provider_client_config).acompletion(
        model=ERGO_MODEL,
        messages=[{"role": "user", "content": "The properties are green and the additionalProperties are three."}],
        response_format=_KeywordNames,
        max_tokens=8192,
    )

    parsed = json.loads(result.choices[0].message.content or "")
    assert set(parsed) == {"properties", "additionalProperties"}
