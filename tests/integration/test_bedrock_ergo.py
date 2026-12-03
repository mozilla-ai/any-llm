import asyncio
import json
import os
import warnings
from typing import Any

import pytest
from pydantic import BaseModel

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError, UnsupportedParameterError
from any_llm.types.completion import ChatCompletion, ChatCompletionMessage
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


# Temporary probe for the open question of whether Ergo can be asked for summarized reasoning,
# and whether a multi-turn request has to carry its reasoning blocks back. It warns with the
# report, so a run that finds the field passes and still shows which field it was, and it asserts
# the capability the model card advertises. Delete it once the answer is in.
ERGO_PROBE_PROMPT = "What is 17 * 23? Think it through, then answer with the number only."

ERGO_PROBE_FIELDS: list[tuple[str, dict[str, Any]]] = [
    ("no extra fields", {}),
    ("reasoning.effort only", {"reasoning": {"effort": "low"}}),
    ("reasoning.summary=auto", {"reasoning": {"effort": "low", "summary": "auto"}}),
    ("reasoning.summary=concise", {"reasoning": {"effort": "low", "summary": "concise"}}),
    ("reasoning.summary=detailed", {"reasoning": {"effort": "low", "summary": "detailed"}}),
    ("reasoning.summary without effort", {"reasoning": {"summary": "auto"}}),
    ("reasoning.generate_summary", {"reasoning": {"effort": "low", "generate_summary": True}}),
    ("reasoning_summary=auto", {"reasoning_summary": "auto"}),
    ("thinking.display=summarized", {"thinking": {"type": "adaptive", "display": "summarized"}}),
]


def _describe_ergo_content(content: list[dict[str, Any]]) -> str:
    """Render the block shapes of a Converse answer, which is what the probe is reading."""
    parts: list[str] = []
    for block in content:
        if "reasoningContent" in block:
            reasoning = block["reasoningContent"]
            reasoning_text = reasoning.get("reasoningText") or {}
            text = reasoning_text.get("text") or ""
            signature = reasoning_text.get("signature") or ""
            redacted = reasoning.get("redactedContent") or b""
            parts.append(
                f"reasoning(text={len(text)} chars, signature={len(signature)} chars, redacted={len(redacted)} B)"
            )
        elif "text" in block:
            parts.append(f"text({len(block['text'])} chars)")
        else:
            parts.append("/".join(block))
    return ", ".join(parts) or "no content blocks"


def _ergo_converse(runtime: Any, **extra: Any) -> dict[str, Any]:
    response: dict[str, Any] = runtime.converse(
        modelId=ERGO_MODEL,
        messages=[{"role": "user", "content": [{"text": ERGO_PROBE_PROMPT}]}],
        inferenceConfig={"maxTokens": 8192},
        **extra,
    )
    return response


def _ergo_probe_runtime() -> Any:
    if not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        pytest.skip("Bedrock bearer token missing")

    from any_llm.providers.bedrock.bedrock import BedrockProvider

    return BedrockProvider(region_name="us-east-1").client


async def test_ergo_reasoning_probe_report(
    provider: LLMProvider, provider_client_config: dict[LLMProvider, dict[str, Any]]
) -> None:
    """Temporary diagnostic: fails with a report of what Ergo's reasoning blocks carry."""
    runtime = _ergo_probe_runtime()
    findings: list[str] = ["Ergo reasoning probe"]

    baseline: list[dict[str, Any]] = []
    winners: list[str] = []
    for name, fields in ERGO_PROBE_FIELDS:
        extra: dict[str, Any] = {"additionalModelRequestFields": fields} if fields else {}
        try:
            response = await asyncio.to_thread(_ergo_converse, runtime, **extra)
        except Exception as exc:
            findings.append(f"{name}: refused -> {exc}")
            continue
        content = response["output"]["message"]["content"]
        findings.append(f"{name}: {_describe_ergo_content(content)}")
        if name == "no extra fields":
            baseline = content
        elif any((block.get("reasoningContent", {}).get("reasoningText") or {}).get("text") for block in content):
            winners.append(name)

    follow_up = {"role": "user", "content": [{"text": "Reply with the first number only."}]}
    replayed = [
        ("replay with reasoning blocks", baseline),
        ("replay without reasoning blocks", [block for block in baseline if "reasoningContent" not in block]),
    ]
    for label, assistant_content in replayed:
        try:
            response = await asyncio.to_thread(
                runtime.converse,
                modelId=ERGO_MODEL,
                messages=[
                    {"role": "user", "content": [{"text": ERGO_PROBE_PROMPT}]},
                    {"role": "assistant", "content": assistant_content},
                    follow_up,
                ],
                inferenceConfig={"maxTokens": 8192},
            )
        except Exception as exc:
            findings.append(f"{label}: refused -> {exc}")
            continue
        findings.append(f"{label}: accepted -> {_describe_ergo_content(response['output']['message']['content'])}")

    llm = _client(provider, provider_client_config)
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    messages: list[dict[str, Any] | ChatCompletionMessage] = [
        {"role": "user", "content": "What's the weather in Seattle? Use the tool."}
    ]
    try:
        first = await llm.acompletion(
            model=ERGO_MODEL, messages=messages, tools=[tool], reasoning_effort="low", max_tokens=8192
        )
        first_message = first.choices[0].message
        findings.append(
            "tool loop turn 1: "
            f"content={len(first_message.content or '')} chars, "
            f"reasoning={len(first_message.reasoning.content) if first_message.reasoning else 0} chars, "
            f"tool_calls={len(first_message.tool_calls or [])}"
        )
        if first_message.tool_calls:
            messages.append(first_message)
            messages.append(
                {"role": "tool", "tool_call_id": first_message.tool_calls[0].id, "content": '{"temp_c": 12}'}
            )
            second = await llm.acompletion(
                model=ERGO_MODEL, messages=messages, tools=[tool], reasoning_effort="low", max_tokens=8192
            )
            findings.append(f"tool loop turn 2: accepted -> {second.choices[0].message.content!r}")
    except Exception as exc:
        findings.append(f"tool loop: refused -> {exc}")

    warnings.warn("\n".join(findings), UserWarning, stacklevel=1)
    assert winners, "no request field made Ergo return summarized reasoning; see the warnings summary"
