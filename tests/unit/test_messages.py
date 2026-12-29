"""Tests for messages()/amessages() SDK API."""

import json
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from inspect import signature
from typing import Any, ClassVar, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from anthropic.types.beta import (
    BetaCacheMissToolsChanged,
    BetaCompactionIterationUsage,
    BetaContainer,
    BetaContainerSkill,
    BetaMessage,
    BetaMessageDeltaUsage,
    BetaMessageIterationUsage,
    BetaStopReason,
    BetaUsage,
)
from anthropic.types.beta.beta_context_management_response import BetaContextManagementResponse
from anthropic.types.beta.beta_diagnostics import BetaDiagnostics as AnthropicBetaDiagnostics
from anthropic.types.beta.parsed_beta_message import ParsedBetaTextBlock
from pydantic import BaseModel, ValidationError
from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.api import amessages, messages
from any_llm.exceptions import UnsupportedParameterError
from any_llm.types.completion import (
    CacheCreationTokenDetails,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CompletionParams,
    CompletionUsage,
    PromptTokensDetails,
)
from any_llm.types.messages import (
    BetaDiagnostics,
    ContentBlock,
    ContentBlockDeltaEvent,
    IterationsUsage,
    MessageContentBlock,
    MessageDeltaEvent,
    MessageDeltaUsage,
    MessageIterationUsage,
    MessageResponse,
    MessagesParams,
    MessageStopEvent,
    MessageStreamEvent,
    MessageUsage,
    ParsedBetaMessage,
    ParsedMessage,
    ParsedTextBlock,
    StopReason,
)
from any_llm.utils.aio import async_iter_to_sync_iter


def test_stop_reason_aliases_anthropic_beta_type() -> None:
    assert StopReason is BetaStopReason


def test_content_block_alias_matches_message_content_block() -> None:
    assert ContentBlock is MessageContentBlock


def test_messages_params_exposes_prompt_cache_key_in_schema() -> None:
    params = MessagesParams(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        prompt_cache_key="tenant-1",
    )

    assert params.prompt_cache_key == "tenant-1"
    assert "prompt_cache_key" in MessagesParams.model_json_schema()["properties"]


def test_messages_params_exposes_service_tier_in_schema() -> None:
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        service_tier="standard_only",
    )

    assert params.service_tier == "standard_only"
    assert "service_tier" in MessagesParams.model_json_schema()["properties"]


def test_messages_params_exposes_inference_geo_in_schema() -> None:
    params = MessagesParams(
        model="claude-opus-5",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        inference_geo="us",
    )

    assert params.inference_geo == "us"
    assert "inference_geo" in MessagesParams.model_json_schema()["properties"]


def test_messages_params_exposes_container_in_schema() -> None:
    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        container="container_123",
    )

    assert params.container == "container_123"
    assert "container" in MessagesParams.model_json_schema()["properties"]


def test_messages_params_accepts_container_skills_object() -> None:
    """The public Messages API must accept Anthropic's container object, not only a string ID."""
    container = {
        "skills": [
            {"type": "anthropic", "skill_id": "xlsx", "version": "latest"},
        ]
    }

    try:
        params = MessagesParams(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": "Create an Excel spreadsheet."}],
            tools=[{"type": "code_execution_20250825", "name": "code_execution"}],
            container=container,
        )
    except ValidationError as exc:
        pytest.fail(f"container skills object should validate, got {exc}")

    dumped = params.model_dump(exclude_none=True)["container"]
    assert dumped == container
    assert params.container == dumped


def test_messages_params_accepts_container_reuse_and_custom_skills() -> None:
    container = {
        "id": "container_123",
        "skills": [
            {"type": "custom", "skill_id": "skill_abc"},
            {"type": "anthropic", "skill_id": "pdf", "version": "latest"},
        ],
    }

    params = MessagesParams(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Continue in the same container."}],
        max_tokens=1024,
        container=container,
    )

    dumped = params.model_dump(exclude_none=True)["container"]
    assert dumped["id"] == "container_123"
    assert dumped["skills"][0] == {"type": "custom", "skill_id": "skill_abc"}
    assert dumped["skills"][1]["skill_id"] == "pdf"
    assert dumped["skills"][1]["version"] == "latest"


def test_messages_params_rejects_malformed_container_skills() -> None:
    with pytest.raises(ValidationError, match="skill_id"):
        MessagesParams(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            container={"skills": [{"type": "anthropic"}]},
        )

    with pytest.raises(ValidationError):
        MessagesParams(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            container={"skills": [{"type": "unknown", "skill_id": "xlsx"}]},
        )

    with pytest.raises(ValidationError):
        MessagesParams(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            container=123,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError, match="extra"):
        MessagesParams(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            container={"skills": [{"type": "anthropic", "skill_id": "xlsx"}], "unexpected": True},
        )

    with pytest.raises(ValidationError, match="extra"):
        MessagesParams(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            container={"skills": [{"type": "anthropic", "skill_id": "xlsx", "unexpected": True}]},
        )


@pytest.mark.parametrize(
    "container",
    [
        {"skills": [{"type": "anthropic", "skill_id": ""}]},
        {"skills": [{"type": "custom", "skill_id": "x" * 65}]},
        {"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": ""}]},
        {"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "v" * 65}]},
        {"skills": [{"type": "anthropic", "skill_id": f"skill-{i}"} for i in range(21)]},
        {},
        {"id": None, "skills": None},
    ],
)
def test_messages_params_rejects_container_skill_limits(container: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MessagesParams(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            container=container,
        )


@pytest.mark.asyncio
async def test_amessages_rejects_container_for_bridged_provider() -> None:
    provider = AnyLLM.create("openai", api_key="sk-test")

    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_acompletion,
        pytest.raises(NotImplementedError, match="container"),
    ):
        await provider.amessages(
            model="gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            container="container_123",
        )

    mock_acompletion.assert_not_called()


@pytest.mark.asyncio
async def test_amessages_rejects_container_skills_object_for_bridged_provider() -> None:
    provider = AnyLLM.create("openai", api_key="sk-test")

    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_acompletion,
        pytest.raises(NotImplementedError, match="container"),
    ):
        await provider.amessages(
            model="gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            container={"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}]},
        )

    mock_acompletion.assert_not_called()


@pytest.mark.asyncio
async def test_amessages_rejects_prompt_cache_key_for_unsupported_provider() -> None:
    pytest.importorskip("boto3")
    from any_llm.providers.bedrock.bedrock import BedrockProvider

    client = Mock()
    provider = BedrockProvider(client=client)

    with pytest.raises(UnsupportedParameterError, match="prompt_cache_key"):
        await provider.amessages(
            model="anthropic.claude-sonnet",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            prompt_cache_key="tenant-1",
        )

    client.converse.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_name", "create_kwargs"),
    [
        ("openai", {"api_key": "sk-test"}),
        ("azureanthropic", {"api_key": "test-key", "api_base": "https://example.services.ai.azure.com/anthropic"}),
    ],
)
async def test_amessages_rejects_inference_geo_for_unsupported_provider(
    provider_name: str, create_kwargs: dict[str, Any]
) -> None:
    provider = AnyLLM.create(provider_name, **create_kwargs)

    with (
        patch.object(provider, "_amessages", new=AsyncMock()) as mock_amessages,
        pytest.raises(UnsupportedParameterError, match="inference_geo"),
    ):
        await provider.amessages(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            inference_geo="us",
        )

    mock_amessages.assert_not_called()


@pytest.mark.asyncio
async def test_amessages_sends_a_bridged_thinking_signature_to_no_provider() -> None:
    """A provider gets the empty signature the bridge's own marker stands for, never the marker."""
    from any_llm.utils.messages_compat import BRIDGED_THINKING_SIGNATURE

    provider = AnyLLM.create("anthropic", api_key="test-key")
    thinking = {"type": "thinking", "thinking": "Look it up first.", "signature": BRIDGED_THINKING_SIGNATURE}

    with patch.object(provider, "_amessages", new=AsyncMock()) as mock_amessages:
        await provider.amessages(
            model="claude-opus-5",
            messages=[
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": [thinking, {"type": "text", "text": "Sunny."}]},
                {"role": "user", "content": "Thanks"},
            ],
            max_tokens=100,
        )

    sent = mock_amessages.call_args.args[0].messages[1]["content"][0]
    assert sent == {**thinking, "signature": ""}


@pytest.mark.asyncio
async def test_amessages_rejects_timeout_for_unsupported_provider() -> None:
    """The bridged messages path routes timeout through the same capability check as completions."""
    pytest.importorskip("ollama")
    from any_llm.providers.ollama.ollama import OllamaProvider

    provider = OllamaProvider(api_base="http://localhost:11434")

    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_acompletion,
        pytest.raises(UnsupportedParameterError, match="timeout"),
    ):
        await provider.amessages(
            model="llama3",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            timeout=5,
        )

    mock_acompletion.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested_timeout", "expected"), [(5, 5), (None, None)])
async def test_amessages_forwards_timeout_for_supported_provider(
    requested_timeout: float | None, expected: float | None
) -> None:
    """A supported provider receives the timeout on the bridged call; an explicit None stays unset."""
    provider = AnyLLM.create("openai", api_key="sk-test")

    with patch.object(provider, "_acompletion", new=AsyncMock()) as mock_acompletion:
        await provider.amessages(
            model="gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            timeout=requested_timeout,
        )

    assert mock_acompletion.await_args is not None
    assert mock_acompletion.await_args.kwargs.get("timeout") == expected


@pytest.mark.asyncio
async def test_messages_invalid_model_format_no_separator() -> None:
    """Test amessages raises ValueError for model without separator."""
    with pytest.raises(
        ValueError,
        match=r"Invalid model format. Expected 'provider:model' or 'provider/model', got 'claude-3'",
    ):
        await amessages(
            "claude-3",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
        )


@pytest.mark.asyncio
async def test_messages_invalid_model_format_empty_provider() -> None:
    """Test amessages raises ValueError for model with empty provider."""
    with pytest.raises(ValueError, match="Invalid model format"):
        await amessages(
            ":claude-3",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
        )


@pytest.mark.asyncio
async def test_messages_invalid_model_format_empty_model() -> None:
    """Test amessages raises ValueError for model with empty model name."""
    with pytest.raises(ValueError, match="Invalid model format"):
        await amessages(
            "anthropic:",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
        )


@pytest.mark.asyncio
async def test_messages_unsupported_provider() -> None:
    """Test amessages raises error for an unsupported provider."""
    with pytest.raises((ValueError, Exception)):
        await amessages(
            "nonexistent:model-name",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
        )


def test_messages_params_model_creation() -> None:
    """Test MessagesParams creates correctly with required fields."""
    from any_llm.types.messages import MessagesParams

    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
    )
    assert params.model == "claude-3-5-sonnet"
    assert params.max_tokens == 1024
    assert len(params.messages) == 1
    assert params.stream is None
    assert params.system is None


def test_messages_params_with_all_fields() -> None:
    """Test MessagesParams with all optional fields populated."""
    from any_llm.types.messages import MessagesParams

    params = MessagesParams(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=4096,
        system="You are helpful.",
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        stream=True,
        stop_sequences=["END"],
        tools=[{"name": "test", "description": "test", "input_schema": {"type": "object", "properties": {}}}],
        tool_choice={"type": "auto"},
        metadata={"user_id": "user-1"},
        thinking={"type": "enabled", "budget_tokens": 8192},
    )
    assert params.system == "You are helpful."
    assert params.temperature == 0.7
    assert params.stream is True
    assert params.stop_sequences == ["END"]
    assert params.tools is not None
    assert len(params.tools) == 1


def test_messages_params_accepts_context_management_and_betas() -> None:
    context_management = {"edits": [{"type": "compact_20260112"}]}
    betas = ["compact-2026-01-12"]

    params = MessagesParams(
        model="claude-opus-5",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
        context_management=context_management,
        betas=betas,
    )

    assert params.context_management == context_management
    assert params.betas == betas


def test_messages_params_rejects_extra_fields() -> None:
    """Test MessagesParams rejects unknown fields (extra='forbid')."""
    from any_llm.types.messages import MessagesParams

    with pytest.raises(ValidationError):
        MessagesParams(
            model="claude-3-5-sonnet",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            unknown_field="value",  # type: ignore[call-arg]
        )


def test_message_response_model() -> None:
    """Test MessageResponse creation."""
    from any_llm.types.messages import MessageResponse, MessageUsage, TextBlock

    resp = MessageResponse(
        id="msg_123",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text="Hello!")],
        model="claude-3-5-sonnet",
        stop_reason="end_turn",
        usage=MessageUsage(input_tokens=10, output_tokens=5),
    )
    assert resp.id == "msg_123"
    block = resp.content[0]
    assert isinstance(block, TextBlock)
    assert block.text == "Hello!"
    assert resp.usage.input_tokens == 10
    assert resp.usage.iterations is None
    assert resp.diagnostics is None


def test_message_usage_preserves_typed_beta_iterations() -> None:
    sdk_usage = BetaUsage.model_validate(
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 90,
                    "output_tokens": 10,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            ],
        }
    )

    usage = MessageUsage.model_validate(sdk_usage, from_attributes=True)

    assert MessageUsage.model_fields["iterations"].annotation == IterationsUsage | None
    assert usage.iterations is not None
    assert isinstance(usage.iterations[0], BetaCompactionIterationUsage)
    assert usage.model_dump()["iterations"][0]["type"] == "compaction"


def test_message_delta_usage_preserves_typed_beta_iterations() -> None:
    sdk_usage = BetaMessageDeltaUsage.model_validate(
        {
            "output_tokens": 20,
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 90,
                    "output_tokens": 10,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            ],
        }
    )

    usage = MessageDeltaUsage.model_validate(sdk_usage, from_attributes=True)

    assert MessageDeltaUsage.model_fields["iterations"].annotation == IterationsUsage | None
    assert usage.iterations is not None
    assert isinstance(usage.iterations[0], BetaCompactionIterationUsage)
    assert usage.model_dump()["iterations"][0]["type"] == "compaction"


_MESSAGE_ITERATION_WITHOUT_MODEL: dict[str, Any] = {
    "type": "message",
    "input_tokens": 90,
    "output_tokens": 10,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
}


@pytest.mark.parametrize("usage_type", [MessageUsage, MessageDeltaUsage])
def test_usage_accepts_a_message_iteration_without_model(usage_type: type[BaseModel]) -> None:
    """The Messages API omits ``model`` on a ``message`` iteration that the SDK types require."""
    usage = usage_type.model_validate(
        {"input_tokens": 100, "output_tokens": 20, "iterations": [_MESSAGE_ITERATION_WITHOUT_MODEL]}
    )

    iteration = usage.iterations[0]  # type: ignore[attr-defined]
    assert isinstance(iteration, MessageIterationUsage)
    assert isinstance(iteration, BetaMessageIterationUsage)
    assert iteration.model is None
    assert iteration.input_tokens == 90


@pytest.mark.parametrize(
    ("sdk_usage_type", "usage_type"), [(BetaUsage, MessageUsage), (BetaMessageDeltaUsage, MessageDeltaUsage)]
)
def test_usage_accepts_an_sdk_message_iteration_without_model(
    sdk_usage_type: type[BaseModel], usage_type: type[BaseModel]
) -> None:
    """The SDK builds responses without validation, so its iteration can lack ``model`` too."""
    sdk_usage = sdk_usage_type.model_construct(
        input_tokens=100,
        output_tokens=20,
        iterations=[BetaMessageIterationUsage.model_construct(**_MESSAGE_ITERATION_WITHOUT_MODEL)],
    )

    usage = usage_type.model_validate(sdk_usage, from_attributes=True)

    iteration = usage.iterations[0]  # type: ignore[attr-defined]
    assert isinstance(iteration, MessageIterationUsage)
    assert iteration.model is None
    assert iteration.output_tokens == 10


def test_usage_keeps_the_model_of_a_message_iteration() -> None:
    usage = MessageUsage.model_validate(
        {
            "input_tokens": 100,
            "output_tokens": 20,
            "iterations": [{**_MESSAGE_ITERATION_WITHOUT_MODEL, "model": "claude-opus-5"}],
        }
    )

    assert usage.iterations is not None
    assert usage.iterations[0].model == "claude-opus-5"  # type: ignore[union-attr]


def test_message_response_preserves_beta_usage_speed_and_container_skills() -> None:
    beta_message = BetaMessage.model_validate(
        {
            "id": "msg_beta",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "content": [],
            "container": {
                "id": "container_1",
                "expires_at": "2026-08-05T00:00:00Z",
                "skills": [{"skill_id": "pdf", "type": "anthropic", "version": "latest"}],
            },
            "usage": {"input_tokens": 10, "output_tokens": 1, "speed": "fast"},
        }
    )

    response = MessageResponse.model_validate(beta_message, from_attributes=True)

    assert response.usage.speed == "fast"
    assert isinstance(response.container, BetaContainer)
    assert response.container.skills is not None
    assert isinstance(response.container.skills[0], BetaContainerSkill)
    assert response.container.skills[0].skill_id == "pdf"


def test_message_response_preserves_typed_beta_telemetry() -> None:
    beta_message = BetaMessage.model_validate(
        {
            "id": "msg_beta",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "content": [{"type": "text", "text": "Done"}],
            "usage": {"input_tokens": 10, "output_tokens": 1},
            "context_management": {
                "applied_edits": [
                    {
                        "type": "clear_tool_uses_20250919",
                        "cleared_input_tokens": 42,
                        "cleared_tool_uses": 2,
                    }
                ]
            },
            "diagnostics": {
                "cache_miss_reason": {
                    "type": "tools_changed",
                    "cache_missed_input_tokens": 7,
                }
            },
        }
    )

    response = MessageResponse.model_validate(beta_message, from_attributes=True)

    assert isinstance(response.context_management, BetaContextManagementResponse)
    applied_edit = response.context_management.applied_edits[0]
    assert applied_edit.cleared_input_tokens == 42
    assert BetaDiagnostics is AnthropicBetaDiagnostics
    assert isinstance(response.diagnostics, AnthropicBetaDiagnostics)
    assert isinstance(response.diagnostics.cache_miss_reason, BetaCacheMissToolsChanged)
    assert response.diagnostics.cache_miss_reason.type == "tools_changed"
    assert response.diagnostics.cache_miss_reason.cache_missed_input_tokens == 7
    dumped = response.model_dump()
    assert dumped["context_management"]["applied_edits"][0]["cleared_input_tokens"] == 42
    assert dumped["diagnostics"]["cache_miss_reason"]["cache_missed_input_tokens"] == 7


def test_message_diagnostics_fallback_supports_the_anthropic_sdk_floor() -> None:
    try:
        from anthropic.types.beta.beta_diagnostics import BetaDiagnostics as AnthropicBetaDiagnostics
    except ImportError:
        diagnostics = BetaDiagnostics.model_validate(
            {
                "cache_miss_reason": {
                    "type": "tools_changed",
                    "cache_missed_input_tokens": 7,
                    "future_field": "preserved",
                }
            }
        )

        reason = cast("dict[str, Any]", diagnostics.cache_miss_reason)
        assert reason["cache_missed_input_tokens"] == 7
        assert diagnostics.model_dump()["cache_miss_reason"]["future_field"] == "preserved"
    else:
        pytest.skip(f"SDK provides {AnthropicBetaDiagnostics.__name__}")


def test_message_delta_event_preserves_typed_context_management() -> None:
    event = MessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": None, "stop_sequence": None},
            "usage": {"output_tokens": 1},
            "context_management": {
                "applied_edits": [
                    {
                        "type": "clear_thinking_20251015",
                        "cleared_input_tokens": 21,
                        "cleared_thinking_turns": 1,
                    }
                ]
            },
        }
    )

    assert isinstance(event.context_management, BetaContextManagementResponse)
    assert event.context_management.applied_edits[0].cleared_input_tokens == 21


def test_message_stream_event_types() -> None:
    """Test that the individual stream event types can be constructed."""
    from any_llm.types.messages import (
        ContentBlockDeltaEvent,
        ContentBlockStartEvent,
        ContentBlockStopEvent,
        MessageDelta,
        MessageDeltaEvent,
        MessageDeltaUsage,
        MessageResponse,
        MessageStartEvent,
        MessageStopEvent,
        MessageUsage,
        TextBlock,
        TextDelta,
    )

    delta_event = ContentBlockDeltaEvent(
        type="content_block_delta",
        index=0,
        delta=TextDelta(type="text_delta", text="Hello"),
    )
    assert delta_event.type == "content_block_delta"
    assert delta_event.index == 0
    assert isinstance(delta_event.delta, TextDelta)
    assert delta_event.delta.text == "Hello"

    start_event = ContentBlockStartEvent(
        type="content_block_start",
        index=0,
        content_block=TextBlock(type="text", text=""),
    )
    assert start_event.type == "content_block_start"
    assert start_event.index == 0

    stop_event = ContentBlockStopEvent(type="content_block_stop", index=0)
    assert stop_event.type == "content_block_stop"

    msg_start = MessageStartEvent(
        type="message_start",
        message=MessageResponse(
            id="msg_test",
            type="message",
            role="assistant",
            content=[],
            model="test",
            stop_reason=None,
            usage=MessageUsage(input_tokens=0, output_tokens=0),
        ),
    )
    assert msg_start.type == "message_start"
    assert msg_start.message.id == "msg_test"

    msg_delta = MessageDeltaEvent(
        type="message_delta",
        delta=MessageDelta(stop_reason="end_turn"),
        usage=MessageDeltaUsage(output_tokens=5),
    )
    assert msg_delta.type == "message_delta"
    assert msg_delta.delta.stop_reason == "end_turn"
    assert msg_delta.usage.output_tokens == 5

    msg_stop = MessageStopEvent(type="message_stop")
    assert msg_stop.type == "message_stop"


def test_messages_exported_from_init() -> None:
    """Test that messages and amessages are exported from any_llm."""
    import any_llm

    assert hasattr(any_llm, "messages")
    assert hasattr(any_llm, "amessages")
    assert "messages" in any_llm.__all__
    assert "amessages" in any_llm.__all__


@pytest.mark.asyncio
async def test_amessages_parameter_capture() -> None:
    """Test that amessages correctly captures and passes all parameters."""
    mock_provider = Mock()
    mock_provider.amessages = AsyncMock(return_value=Mock())

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        await amessages(
            model="openai:gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            system="Be helpful",
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            stop_sequences=["END"],
            tools=[{"name": "test", "input_schema": {}}],
            tool_choice={"type": "auto"},
            metadata={"user_id": "u1"},
            thinking={"type": "enabled", "budget_tokens": 4096},
            prompt_cache_key="tenant-1",
            service_tier="standard_only",
            api_key="sk-test",
            api_base="https://custom.example.com",
        )

        from any_llm.constants import LLMProvider

        mock_create.assert_called_once_with(
            LLMProvider.OPENAI,
            api_key="sk-test",
            api_base="https://custom.example.com",
        )

        mock_provider.amessages.assert_called_once()
        call_args = mock_provider.amessages.call_args
        assert call_args.kwargs["model"] == "gpt-4"
        assert call_args.kwargs["messages"] == [{"role": "user", "content": "Hello"}]
        assert call_args.kwargs["max_tokens"] == 1024
        assert call_args.kwargs["system"] == "Be helpful"
        assert call_args.kwargs["temperature"] == 0.7
        assert call_args.kwargs["top_p"] == 0.9
        assert call_args.kwargs["top_k"] == 40
        assert call_args.kwargs["stop_sequences"] == ["END"]
        assert call_args.kwargs["tools"] == [{"name": "test", "input_schema": {}}]
        assert call_args.kwargs["tool_choice"] == {"type": "auto"}
        assert call_args.kwargs["metadata"] == {"user_id": "u1"}
        assert call_args.kwargs["thinking"] == {"type": "enabled", "budget_tokens": 4096}
        assert call_args.kwargs["prompt_cache_key"] == "tenant-1"
        assert call_args.kwargs["service_tier"] == "standard_only"


@pytest.mark.asyncio
async def test_amessages_forwards_typed_messages_params() -> None:
    assert "prompt_cache_key" in signature(amessages).parameters
    assert "service_tier" in signature(amessages).parameters
    assert "context_management" in signature(amessages).parameters
    assert "betas" in signature(amessages).parameters
    assert "container" in signature(amessages).parameters
    assert "inference_geo" in signature(amessages).parameters
    assert "timeout" in signature(amessages).parameters
    assert "prompt_cache_key" in signature(AnyLLM.amessages).parameters
    assert "service_tier" in signature(AnyLLM.amessages).parameters
    assert "context_management" in signature(AnyLLM.amessages).parameters
    assert "betas" in signature(AnyLLM.amessages).parameters
    assert "container" in signature(AnyLLM.amessages).parameters
    assert "inference_geo" in signature(AnyLLM.amessages).parameters
    assert "timeout" in signature(AnyLLM.amessages).parameters

    mock_provider = Mock()
    mock_provider.amessages = AsyncMock(return_value=Mock())
    context_management = {"edits": [{"type": "compact_20260112"}]}
    betas = ["compact-2026-01-12"]

    with patch("any_llm.any_llm.AnyLLM.create", return_value=mock_provider):
        await amessages(
            model="claude-opus-5",
            provider="anthropic",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            prompt_cache_key="tenant-1",
            service_tier="standard_only",
            context_management=context_management,
            betas=betas,
            container="container_123",
            inference_geo="us",
            timeout=30,
        )

    call_kwargs = mock_provider.amessages.await_args.kwargs
    assert call_kwargs["prompt_cache_key"] == "tenant-1"
    assert call_kwargs["service_tier"] == "standard_only"
    assert call_kwargs["context_management"] == context_management
    assert call_kwargs["betas"] == betas
    assert call_kwargs["container"] == "container_123"
    assert call_kwargs["inference_geo"] == "us"
    assert call_kwargs["timeout"] == 30


def test_messages_returns_parsed_beta_message_without_treating_it_as_a_stream() -> None:
    class Answer(BaseModel):
        value: str

    parsed_message = ParsedBetaMessage[Answer](
        id="msg_beta_parse",
        type="message",
        role="assistant",
        model="claude-opus-5",
        stop_reason="end_turn",
        content=[
            ParsedBetaTextBlock[Answer](
                type="text",
                text='{"value":"ok"}',
                parsed_output=Answer(value="ok"),
            )
        ],
        usage=BetaUsage(input_tokens=1, output_tokens=1),
    )
    mock_provider = Mock(spec=AnyLLM)
    mock_provider.amessages = AsyncMock(return_value=parsed_message)

    result = AnyLLM.messages(
        mock_provider,
        model="claude-opus-5",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        context_management={"edits": [{"type": "compact_20260112"}]},
        output_format=Answer,
    )

    assert result is parsed_message
    assert parsed_message.parsed_output == Answer(value="ok")


def test_messages_forwards_typed_messages_params() -> None:
    assert "prompt_cache_key" in signature(messages).parameters
    assert "service_tier" in signature(messages).parameters
    assert "context_management" in signature(messages).parameters
    assert "betas" in signature(messages).parameters
    assert "container" in signature(messages).parameters
    assert "inference_geo" in signature(messages).parameters
    assert "timeout" in signature(messages).parameters
    assert "prompt_cache_key" in signature(AnyLLM.messages).parameters
    assert "service_tier" in signature(AnyLLM.messages).parameters
    assert "context_management" in signature(AnyLLM.messages).parameters
    assert "betas" in signature(AnyLLM.messages).parameters
    assert "container" in signature(AnyLLM.messages).parameters
    assert "inference_geo" in signature(AnyLLM.messages).parameters
    assert "timeout" in signature(AnyLLM.messages).parameters

    mock_provider = Mock()
    mock_provider.messages = Mock(return_value=Mock())
    context_management = {"edits": [{"type": "compact_20260112"}]}
    betas = ["compact-2026-01-12"]

    with patch("any_llm.any_llm.AnyLLM.create", return_value=mock_provider):
        messages(
            model="claude-opus-5",
            provider="anthropic",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=1024,
            prompt_cache_key="tenant-1",
            service_tier="standard_only",
            context_management=context_management,
            betas=betas,
            container="container_123",
            inference_geo="us",
            timeout=30,
        )

    call_kwargs = mock_provider.messages.call_args.kwargs
    assert call_kwargs["prompt_cache_key"] == "tenant-1"
    assert call_kwargs["service_tier"] == "standard_only"
    assert call_kwargs["context_management"] == context_management
    assert call_kwargs["betas"] == betas
    assert call_kwargs["container"] == "container_123"
    assert call_kwargs["inference_geo"] == "us"
    assert call_kwargs["timeout"] == 30


@pytest.mark.asyncio
async def test_amessages_with_explicit_provider() -> None:
    """Test amessages with explicit provider parameter."""
    mock_provider = Mock()
    mock_provider.amessages = AsyncMock(return_value=Mock())

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        await amessages(
            model="gpt-4",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=100,
            provider="openai",
        )

        from any_llm.constants import LLMProvider

        mock_create.assert_called_once_with(LLMProvider.OPENAI, api_key=None, api_base=None)
        call_args = mock_provider.amessages.call_args
        assert call_args.kwargs["model"] == "gpt-4"


@pytest.mark.asyncio
async def test_amessages_with_client_args() -> None:
    """Test amessages passes client_args to provider creation."""
    mock_provider = Mock()
    mock_provider.amessages = AsyncMock(return_value=Mock())

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        await amessages(
            model="openai:gpt-4",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=100,
            client_args={"timeout": 30},
        )

        from any_llm.constants import LLMProvider

        mock_create.assert_called_once_with(LLMProvider.OPENAI, api_key=None, api_base=None, timeout=30)


@pytest.mark.asyncio
async def test_default_amessages_non_streaming() -> None:
    """Test default _amessages implementation converts Completions to Messages format."""
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionMessage,
        Choice,
        CompletionUsage,
    )
    from any_llm.types.messages import MessageResponse, MessagesParams

    mock_completion = ChatCompletion(
        id="chatcmpl-test",
        model="gpt-4",
        created=0,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="stop", message=ChatCompletionMessage(role="assistant", content="Hi!"))],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_completion)

    from any_llm.any_llm import AnyLLM

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        prompt_cache_key="tenant-1",
        service_tier="standard_only",
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert isinstance(result, MessageResponse)
    assert result.id == "chatcmpl-test"
    assert result.content[0].type == "text"
    assert result.content[0].text == "Hi!"
    assert result.stop_reason == "end_turn"
    assert result.usage.input_tokens == 10
    completion_params = mock_provider._acompletion.await_args.args[0]
    assert completion_params.prompt_cache_key == "tenant-1"
    assert completion_params.service_tier == "standard_only"
    assert "prompt_cache_key" not in mock_provider._acompletion.await_args.kwargs
    assert "service_tier" not in mock_provider._acompletion.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsupported_params",
    [
        {"context_management": {"edits": [{"type": "compact_20260112"}]}},
        {"betas": ["compact-2026-01-12"]},
        {"safeguards": [{"type": "dangerous_tool_use"}]},
    ],
)
async def test_default_amessages_rejects_anthropic_beta_params(unsupported_params: dict[str, Any]) -> None:
    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        **unsupported_params,
    )

    with pytest.raises(NotImplementedError, match="native Anthropic Messages"):
        await AnyLLM._amessages(Mock(), params)


@pytest.mark.asyncio
async def test_default_amessages_streaming() -> None:
    """Test default _amessages streaming converts ChatCompletionChunks to MessageStreamEvents."""
    from any_llm.types.completion import (
        ChatCompletionChunk,
        ChoiceDelta,
        ChunkChoice,
    )
    from any_llm.types.messages import MessagesParams

    async def mock_stream() -> Any:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hello"), finish_reason=None)],
        )
        yield ChatCompletionChunk(
            id="chunk-2",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
        )

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    from any_llm.any_llm import AnyLLM

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    events = []
    async for event in result:
        events.append(event)

    types = [e.type for e in events]
    assert "message_start" in types
    assert "content_block_start" in types
    assert "content_block_delta" in types
    assert "content_block_stop" in types
    assert "message_delta" in types
    assert "message_stop" in types


@pytest.mark.asyncio
async def test_default_amessages_streaming_aclose_closes_the_provider_stream() -> None:
    """Closing the bridged event stream early must close the completion stream it wraps, not leave it to the GC."""
    closed = False

    async def provider_stream() -> Any:
        nonlocal closed
        try:
            for text in ("Hello", " world", " again"):
                yield ChatCompletionChunk(
                    id="chunk",
                    model="gpt-4",
                    created=0,
                    object="chat.completion.chunk",
                    choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=text), finish_reason=None)],
                )
        finally:
            closed = True

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=provider_stream())
    params = MessagesParams(model="gpt-4", messages=[{"role": "user", "content": "Hello"}], max_tokens=100, stream=True)

    result = await AnyLLM._amessages(mock_provider, params)
    assert isinstance(result, AsyncGenerator)
    await anext(result)
    assert not closed
    await result.aclose()

    assert closed


@pytest.mark.asyncio
async def test_default_amessages_streaming_closes_the_provider_stream_when_it_fails() -> None:
    """A provider stream that raises mid-way is still closed, and its error is the one the caller sees."""
    closed = False

    async def failing_stream() -> Any:
        nonlocal closed
        try:
            yield ChatCompletionChunk(
                id="chunk",
                model="gpt-4",
                created=0,
                object="chat.completion.chunk",
                choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hello"), finish_reason=None)],
            )
            msg = "provider went away"
            raise RuntimeError(msg)
        finally:
            closed = True

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=failing_stream())
    params = MessagesParams(model="gpt-4", messages=[{"role": "user", "content": "Hello"}], max_tokens=100, stream=True)

    result = await AnyLLM._amessages(mock_provider, params)
    assert isinstance(result, AsyncGenerator)
    with pytest.raises(RuntimeError, match="provider went away"):
        async for _ in result:
            pass

    assert closed


@pytest.mark.asyncio
async def test_default_amessages_streaming_requests_include_usage() -> None:
    """Streaming through the bridge must ask the backend for usage, otherwise
    OpenAI-compatible providers emit no usage-only chunk and the trailing-chunk
    capture has nothing to report."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
        )

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))
    async for _ in result:  # drive the generator so _acompletion is invoked
        pass

    completion_params = mock_provider._acompletion.call_args.args[0]
    assert completion_params.stream is True
    assert completion_params.stream_options == {"include_usage": True}


@pytest.mark.asyncio
async def test_default_amessages_non_streaming_omits_include_usage() -> None:
    """A non-streaming bridge call has no usage-only chunk to request."""
    mock_completion = ChatCompletion(
        id="c",
        model="gpt-4",
        created=0,
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )
        ],
    )
    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_completion)

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=False,
    )
    await AnyLLM._amessages(mock_provider, params)

    completion_params = mock_provider._acompletion.call_args.args[0]
    assert completion_params.stream_options is None


@pytest.mark.asyncio
async def test_default_amessages_streaming_usage_from_trailing_chunk() -> None:
    """Usage (incl. cache) from a trailing usage-only chunk after finish_reason is reported in message_delta."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hello"), finish_reason=None)],
        )
        yield ChatCompletionChunk(
            id="chunk-2",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
        )
        yield ChatCompletionChunk(
            id="chunk-3",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[],
            usage=CompletionUsage(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=80,
                    cache_write_tokens=12,
                    cache_creation_token_details=CacheCreationTokenDetails(
                        ephemeral_5m_input_tokens=7,
                        ephemeral_1h_input_tokens=5,
                    ),
                ),
            ),
        )

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    events = [event async for event in result]
    delta = next(e for e in events if isinstance(e, MessageDeltaEvent))
    # Anthropic's input_tokens and cache_read_input_tokens are disjoint, so the cached
    # count is subtracted out of the 100-token OpenAI prompt total rather than copied
    # alongside it.
    assert delta.usage.input_tokens == 8
    assert delta.usage.output_tokens == 50
    assert delta.usage.cache_read_input_tokens == 80
    assert delta.usage.cache_creation_input_tokens == 12
    assert "cache_creation" not in delta.usage.model_dump()
    assert (
        delta.usage.input_tokens
        + (delta.usage.cache_read_input_tokens or 0)
        + (delta.usage.cache_creation_input_tokens or 0)
        == 100
    )
    assert delta.delta.stop_reason == "end_turn"
    assert events[-1].type == "message_stop"


@pytest.mark.asyncio
async def test_default_amessages_streaming_flushes_usage_when_stream_fails() -> None:
    """A stream that raises mid-iteration still emits a message_delta with the accumulated usage."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
            usage=CompletionUsage(
                prompt_tokens=100,
                completion_tokens=10,
                total_tokens=110,
                prompt_tokens_details=PromptTokensDetails(
                    cache_write_tokens=12,
                    cache_creation_token_details=CacheCreationTokenDetails(
                        ephemeral_5m_input_tokens=7,
                        ephemeral_1h_input_tokens=5,
                    ),
                ),
            ),
        )
        msg = "provider stream dropped"
        raise RuntimeError(msg)

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    seen: list[Any] = []

    async def consume() -> None:
        async for event in result:
            seen.append(event)

    with pytest.raises(RuntimeError, match="provider stream dropped"):
        await consume()

    delta = next(e for e in seen if isinstance(e, MessageDeltaEvent))
    assert delta.usage.input_tokens == 88
    assert delta.usage.output_tokens == 10
    assert delta.usage.cache_creation_input_tokens == 12
    assert "cache_creation" not in delta.usage.model_dump()
    assert delta.delta.stop_reason is None
    assert all(e.type not in ("message_stop", "content_block_stop") for e in seen)


@pytest.mark.asyncio
async def test_default_amessages_streaming_failure_after_finish_reason_reports_no_stop_reason() -> None:
    """A stream that emits finish_reason and then fails must not report a completion stop_reason."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
            usage=CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
        )
        yield ChatCompletionChunk(
            id="chunk-2",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
        )
        # The trailing usage-only chunk never arrives; the provider stream drops instead.
        msg = "provider stream dropped"
        raise RuntimeError(msg)

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    seen: list[Any] = []

    async def consume() -> None:
        async for event in result:
            seen.append(event)

    with pytest.raises(RuntimeError, match="provider stream dropped"):
        await consume()

    delta = next(e for e in seen if isinstance(e, MessageDeltaEvent))
    assert delta.usage.input_tokens == 100
    assert delta.usage.output_tokens == 10
    # Even though finish_reason="stop" was seen, the failure path must report stop_reason=None
    # so consumers cannot mistake the flushed delta for a successful completion.
    assert delta.delta.stop_reason is None
    # message_stop stays reserved for clean completion; it must never appear on the failure path.
    # (content_block_stop legitimately appears here: the content block was closed when finish_reason arrived.)
    assert all(e.type != "message_stop" for e in seen)


@pytest.mark.asyncio
async def test_default_amessages_streaming_failure_before_first_chunk_emits_nothing() -> None:
    """A stream that fails before producing any chunk emits no events, only the exception."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        msg = "connect failed"
        raise RuntimeError(msg)
        yield  # unreachable, makes this function an async generator

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    seen: list[Any] = []

    async def consume() -> None:
        async for event in result:
            seen.append(event)

    with pytest.raises(RuntimeError, match="connect failed"):
        await consume()
    assert seen == []


@pytest.mark.asyncio
async def test_default_amessages_streaming_early_close_is_clean() -> None:
    """Closing the event stream before it is exhausted does not raise from the cleanup path."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hello"), finish_reason=None)],
        )
        yield ChatCompletionChunk(
            id="chunk-2",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=" world"), finish_reason=None)],
        )

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert isinstance(result, AsyncGenerator)

    first = await anext(result)
    assert first.type == "message_start"
    await result.aclose()


@pytest.mark.asyncio
async def test_default_amessages_streaming_close_after_failure_flush_is_clean() -> None:
    """Closing the stream at the failure-path usage flush does not raise from the cleanup path."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="Hi"), finish_reason=None)],
            usage=CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
        )
        msg = "provider stream dropped"
        raise RuntimeError(msg)

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert isinstance(result, AsyncGenerator)

    delta: MessageDeltaEvent | None = None
    async for event in result:
        if isinstance(event, MessageDeltaEvent):
            delta = event
            break
    assert delta is not None
    assert delta.usage.input_tokens == 100
    await result.aclose()


@pytest.mark.parametrize(
    "delta",
    [
        ChoiceDelta(content="The capital of France is Par"),
        ChoiceDelta(
            tool_calls=[
                ChoiceDeltaToolCall(
                    index=0,
                    id="call_1",
                    type="function",
                    function=ChoiceDeltaToolCallFunction(name="get_weather", arguments='{"city": "Par'),
                )
            ]
        ),
        ChoiceDelta(refusal="I can't help with"),
    ],
    ids=["text", "tool_arguments", "refusal"],
)
@pytest.mark.asyncio
async def test_default_amessages_streaming_no_finish_reason_is_not_a_completion(delta: ChoiceDelta) -> None:
    """A stream that ends before any chunk carries a finish_reason was cut short and must not end the message."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        yield ChatCompletionChunk(
            id="chunk-1",
            model="gpt-4",
            created=0,
            object="chat.completion.chunk",
            choices=[ChunkChoice(index=0, delta=delta, finish_reason=None)],
            usage=CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
        )

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    events = [event async for event in result]
    assert [e.type for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "message_delta",
    ]
    delta_event = events[-1]
    assert isinstance(delta_event, MessageDeltaEvent)
    assert delta_event.delta.stop_reason is None
    assert delta_event.usage.output_tokens == 10


@pytest.mark.asyncio
async def test_default_amessages_streaming_empty_stream_emits_nothing() -> None:
    """A stream that ends without producing any chunks emits no events."""

    async def mock_stream() -> AsyncIterator[ChatCompletionChunk]:
        return
        yield  # unreachable, makes this function an async generator

    mock_provider = Mock()
    mock_provider._acompletion = AsyncMock(return_value=mock_stream())

    params = MessagesParams(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=100,
        stream=True,
    )
    result = await AnyLLM._amessages(mock_provider, params)
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))

    events = [event async for event in result]
    assert events == []


def test_supports_messages_flag() -> None:
    """Test that SUPPORTS_MESSAGES defaults to True."""
    from any_llm.any_llm import AnyLLM

    assert AnyLLM.SUPPORTS_MESSAGES is True


def test_supports_messages_native_flags() -> None:
    """Test that SUPPORTS_MESSAGES_NATIVE distinguishes native from bridged providers."""
    from any_llm.providers.anthropic.base import BaseAnthropicProvider
    from any_llm.providers.meta.meta import MetaProvider
    from any_llm.providers.openai.base import BaseOpenAIProvider
    from any_llm.providers.otari.otari import OtariProvider

    assert AnyLLM.SUPPORTS_MESSAGES_NATIVE is False
    assert BaseOpenAIProvider.SUPPORTS_MESSAGES_NATIVE is False
    assert BaseAnthropicProvider.SUPPORTS_MESSAGES_NATIVE is True
    assert MetaProvider.SUPPORTS_MESSAGES_NATIVE is True
    assert OtariProvider.SUPPORTS_MESSAGES_NATIVE is True


def test_supports_messages_native_matches_amessages_override() -> None:
    """SUPPORTS_MESSAGES_NATIVE agrees with whether the provider overrides `_amessages`."""
    from any_llm.providers.openai.base import BaseOpenAIProvider

    # BaseOpenAIProvider._amessages is still a bridge (Completions, or Responses for tools +
    # thinking), not a native Messages pass-through.
    bridges = {AnyLLM._amessages, BaseOpenAIProvider._amessages}
    for provider_name in AnyLLM.get_supported_providers():
        if sys.version_info >= (3, 14) and provider_name in {"voyage", "watsonx"}:
            continue
        provider_class = AnyLLM.get_provider_class(provider_name)
        overrides = provider_class._amessages not in bridges
        assert provider_class.SUPPORTS_MESSAGES_NATIVE is overrides, provider_name


def test_supports_messages_matches_available_backend() -> None:
    """Providers only advertise Messages when they support native Messages or chat completions."""
    for provider_name in AnyLLM.get_supported_providers():
        if sys.version_info >= (3, 14) and provider_name in {"voyage", "watsonx"}:
            continue
        provider_class = AnyLLM.get_provider_class(provider_name)
        can_serve_messages = provider_class.SUPPORTS_MESSAGES_NATIVE or provider_class.SUPPORTS_COMPLETION
        assert provider_class.SUPPORTS_MESSAGES is can_serve_messages, provider_name


def test_provider_metadata_messages_native() -> None:
    """Test that ProviderMetadata reports messages_native correctly."""
    anthropic_meta = AnyLLM.get_provider_class("anthropic").get_provider_metadata()
    assert anthropic_meta.messages is True
    assert anthropic_meta.messages_native is True

    meta_meta = AnyLLM.get_provider_class("meta").get_provider_metadata()
    assert meta_meta.messages is True
    assert meta_meta.messages_native is True

    otari_meta = AnyLLM.get_provider_class("otari").get_provider_metadata()
    assert otari_meta.messages is True
    assert otari_meta.messages_native is True

    bedrock_meta = AnyLLM.get_provider_class("bedrock").get_provider_metadata()
    assert bedrock_meta.messages is True
    assert bedrock_meta.messages_native is True

    openai_meta = AnyLLM.get_provider_class("openai").get_provider_metadata()
    assert openai_meta.messages is True
    assert openai_meta.messages_native is False


def test_serves_messages_natively_defaults_to_the_provider_flag() -> None:
    """A provider that does not answer per model answers with SUPPORTS_MESSAGES_NATIVE for every model."""
    assert AnyLLM.get_provider_class("anthropic").serves_messages_natively("claude-haiku-4-5") is True
    assert AnyLLM.get_provider_class("openai").serves_messages_natively("gpt-5-nano") is False


def test_sync_messages_returns_message_response() -> None:
    """Test that the sync messages() wrapper returns MessageResponse for non-streaming."""
    from any_llm.types.messages import MessageUsage, TextBlock

    mock_response = MessageResponse(
        id="msg_test",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text="Hi!")],
        model="test-model",
        stop_reason="end_turn",
        usage=MessageUsage(input_tokens=5, output_tokens=3),
    )

    mock_provider = Mock()
    mock_provider.messages = Mock(return_value=mock_response)

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        from any_llm.api import messages as sync_messages

        result = sync_messages(
            model="openai:gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
        )

    assert isinstance(result, MessageResponse)
    assert result.content[0].type == "text"


class _StreamingHandler(BaseHTTPRequestHandler):
    """Serves a fixed SSE chat-completion-chunk stream, like a real OpenAI-compatible endpoint."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(content_length)

        events: list[dict[str, Any]] = [
            {
                "id": "chunk-1",
                "object": "chat.completion.chunk",
                "created": 1234567890,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}],
            },
            {
                "id": "chunk-2",
                "object": "chat.completion.chunk",
                "created": 1234567890,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}],
            },
            {
                "id": "chunk-3",
                "object": "chat.completion.chunk",
                "created": 1234567890,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        body += "data: [DONE]\n\n"
        encoded = body.encode()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return


class _CapturingHandler(BaseHTTPRequestHandler):
    """Records every request body, then answers like a minimal OpenAI-compatible endpoint."""

    protocol_version = "HTTP/1.1"
    captured: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length)
        type(self).captured.append(json.loads(raw or b"{}"))

        encoded = json.dumps(
            {
                "id": "capture-1",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return


def test_messages_bridge_forwards_thinking_tool_result_and_parallel_flag_on_the_wire() -> None:
    """Regression test for #1311.

    Asserts the encode side against the bytes an OpenAI-compatible backend actually receives,
    rather than against the intermediate params dict, because every one of these losses was
    invisible in the response: the request returned 200 with the field silently gone. Exercises
    the real OpenAI SDK and httpx against a local server, with no live provider or API key.
    """
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    _CapturingHandler.captured = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CapturingHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        api_base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        provider = AnyLLM.create_openai_compatible(name="local-capture", api_base=api_base, api_key="test")
        provider.messages(
            model="test-model",
            messages=[
                {"role": "user", "content": "take a screenshot"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "call the tool", "signature": "sig-abc"},
                        {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": True,
                            "content": [
                                {"type": "text", "text": "partial capture:"},
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": png},
                                },
                            ],
                        }
                    ],
                },
            ],
            max_tokens=32,
            tools=[{"name": "screenshot", "description": "grab the screen", "input_schema": {"type": "object"}}],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert len(_CapturingHandler.captured) == 1
    body = _CapturingHandler.captured[0]

    assert body["parallel_tool_calls"] is False

    assistant = body["messages"][1]
    assert assistant["reasoning_content"] == "call the tool"
    assert "extra_content" not in assistant

    tool_message = body["messages"][2]
    assert tool_message["role"] == "tool"
    assert tool_message["content"] == "Error: partial capture:"
    assert "is_error" not in tool_message

    attachment = body["messages"][3]
    assert attachment["role"] == "user"
    assert attachment["content"] == [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}]


def test_sync_messages_streaming_consumes_response_on_a_single_event_loop() -> None:
    """Regression test for #1253.

    The sync `messages(stream=True)` path used to open the async response with
    `run_async_in_sync()` on one worker event loop and then hand the resulting
    async iterator to `async_iter_to_sync_iter()`, which consumed it on a second,
    unrelated event loop. httpx/anyio objects created by the OpenAI SDK are bound
    to the loop that opened the stream, so reading them from a different loop
    raised `RuntimeError: <asyncio.locks.Event object ...> is bound to a different
    event loop`. This exercises the real OpenAI SDK, httpx, and anyio against a
    local server, with no live provider or API key required.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        api_base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        provider = AnyLLM.create_openai_compatible(name="local-messages", api_base=api_base, api_key="test")

        stream = cast(
            "Iterator[MessageStreamEvent]",
            provider.messages(
                model="test-model",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=32,
                stream=True,
            ),
        )
        events = list(stream)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    types = [event.type for event in events]
    assert "content_block_delta" in types
    assert types[-1] == "message_stop"

    text = "".join(
        event.delta.text
        for event in events
        if isinstance(event, ContentBlockDeltaEvent) and event.delta.type == "text_delta"
    )
    assert text == "Hello world"


def test_sync_messages_bridges_an_iterator_and_forwards_allow_running_loop() -> None:
    """A provider that hands back an iterator without `stream` still bridges to a sync iterator.

    The streaming branch keys off `kwargs["stream"]`, so this covers the fallback that
    converts a non-streaming call's async iterator, mirroring the same fallback in
    `completion()` and `responses()`. `allow_running_loop` is asserted on the bridge call
    rather than through behavior: the fallback is only reachable with no running loop, so
    the flag changes nothing observable there, and dropping it would silently leave the
    bridge on its own default of True.
    """

    async def event_stream() -> AsyncIterator[MessageStreamEvent]:
        yield MessageStopEvent(type="message_stop")

    mock_provider = Mock(spec=AnyLLM)
    mock_provider.amessages = AsyncMock(return_value=event_stream())

    with patch("any_llm.any_llm.async_iter_to_sync_iter", wraps=async_iter_to_sync_iter) as bridge:
        result = AnyLLM.messages(
            mock_provider,
            model="gpt-5.6",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            allow_running_loop=False,
        )
        events = list(cast("Iterator[MessageStreamEvent]", result))

    assert [event.type for event in events] == ["message_stop"]
    assert bridge.call_args.kwargs["allow_running_loop"] is False


@pytest.mark.asyncio
async def test_amessages_constructs_params_correctly() -> None:
    """Test that AnyLLM.amessages builds MessagesParams and delegates to _amessages."""
    from any_llm.any_llm import AnyLLM
    from any_llm.types.messages import MessagesParams

    mock_response = Mock(spec=MessageResponse)
    mock_provider = Mock()
    mock_provider._amessages = AsyncMock(return_value=mock_response)

    result = await AnyLLM.amessages(
        mock_provider,
        model="test-model",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=512,
        system="Be helpful",
        temperature=0.5,
    )
    assert result is mock_response

    call_args = mock_provider._amessages.call_args
    params = call_args.args[0]
    assert isinstance(params, MessagesParams)
    assert params.model == "test-model"
    assert params.max_tokens == 512
    assert params.system == "Be helpful"
    assert params.temperature == 0.5


def _json_completion(content: str = '{"city_name": "Paris"}') -> Any:
    from any_llm.types.completion import ChatCompletion

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        }
    )


def _openai_provider() -> Any:
    from any_llm import AnyLLM

    with patch("any_llm.providers.openai.base.AsyncOpenAI"):
        return AnyLLM.create("openai", api_key="test-key")


@pytest.mark.asyncio
async def test_amessages_output_format_returns_parsed_message() -> None:
    """A Pydantic output_format returns Anthropic's ParsedMessage via the completion bridge."""
    from pydantic import BaseModel

    class City(BaseModel):
        city_name: str

    provider = _openai_provider()
    provider._acompletion = AsyncMock(return_value=_json_completion())

    result = await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Capital of France?"}],
        max_tokens=128,
        output_format=City,
    )

    assert isinstance(result, ParsedMessage)
    assert isinstance(result.parsed_output, City)
    assert result.parsed_output.city_name == "Paris"
    block = result.content[0]
    assert isinstance(block, ParsedTextBlock)
    assert block.parsed_output == result.parsed_output

    # output_format is bridged to the completion call as response_format.
    completion_params = provider._acompletion.call_args.args[0]
    assert completion_params.response_format is City


@pytest.mark.asyncio
async def test_amessages_output_format_dataclass() -> None:
    """A dataclass output_format is parsed into a ParsedMessage too."""
    import dataclasses

    @dataclasses.dataclass
    class City:
        city_name: str

    provider = _openai_provider()
    provider._acompletion = AsyncMock(return_value=_json_completion())

    result = await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Capital of France?"}],
        max_tokens=128,
        output_format=City,
    )

    assert isinstance(result, ParsedMessage)
    assert isinstance(result.parsed_output, City)
    assert result.parsed_output.city_name == "Paris"


@pytest.mark.asyncio
async def test_amessages_output_format_empty_content_leaves_parsed_none() -> None:
    """When the completion returns no text, parsed_output stays None rather than erroring."""
    from pydantic import BaseModel

    class City(BaseModel):
        city_name: str

    provider = _openai_provider()
    provider._acompletion = AsyncMock(return_value=_json_completion(content=""))

    result = await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=128,
        output_format=City,
    )

    assert isinstance(result, ParsedMessage)
    assert result.parsed_output is None


@pytest.mark.asyncio
async def test_amessages_output_format_refusal_returns_parsed_message() -> None:
    """A refused structured-output turn returns stop_reason='refusal' with the refusal text instead of raising."""
    from pydantic import BaseModel

    from any_llm.types.completion import ChatCompletion

    class City(BaseModel):
        city_name: str

    provider = _openai_provider()
    provider._acompletion = AsyncMock(
        return_value=ChatCompletion.model_validate(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": None, "refusal": "I cannot help with that."},
                    }
                ],
            }
        )
    )

    result = await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=128,
        output_format=City,
    )

    assert isinstance(result, ParsedMessage)
    assert result.stop_reason == "refusal"
    assert result.parsed_output is None
    block = result.content[0]
    assert isinstance(block, ParsedTextBlock)
    assert block.text == "I cannot help with that."


@pytest.mark.asyncio
async def test_amessages_output_format_rejects_streaming() -> None:
    """output_format combined with stream=True raises ValueError."""
    from pydantic import BaseModel

    class City(BaseModel):
        city_name: str

    provider = _openai_provider()
    provider._acompletion = AsyncMock(return_value=_json_completion())

    with pytest.raises(ValueError, match="stream is not supported for output_format"):
        await provider.amessages(
            model="test-model",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=128,
            output_format=City,
            stream=True,
        )


@pytest.mark.asyncio
async def test_amessages_output_config_dict_returns_parsed_message() -> None:
    """A raw output_config dict yields a ParsedMessage with plain-JSON parsed_output via the bridge."""
    output_config = {"format": {"type": "json_schema", "schema": {"type": "object", "title": "City"}}}

    provider = _openai_provider()
    provider._acompletion = AsyncMock(return_value=_json_completion())

    result = await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Capital of France?"}],
        max_tokens=128,
        output_format=output_config,
    )

    assert isinstance(result, ParsedMessage)
    # No Python type: parsed_output is the JSON-loaded object.
    assert result.parsed_output == {"city_name": "Paris"}
    block = result.content[0]
    assert isinstance(block, ParsedTextBlock)
    assert block.parsed_output == {"city_name": "Paris"}

    # The output_config schema is bridged as an OpenAI json_schema response_format.
    completion_params = provider._acompletion.call_args.args[0]
    assert completion_params.response_format == {
        "type": "json_schema",
        "json_schema": {"name": "City", "schema": {"type": "object", "title": "City"}},
    }


@pytest.mark.asyncio
async def test_amessages_effort_only_output_config_streams() -> None:
    """An effort-only output_config asks for no structured output, so streaming is not refused."""
    provider = _openai_provider()
    provider._amessages = AsyncMock(return_value=AsyncMock())

    await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=128,
        output_format={"effort": "high"},
        stream=True,
    )

    assert provider._amessages.call_args.args[0].output_format == {"effort": "high"}


@pytest.mark.asyncio
async def test_amessages_output_config_dict_streams_through_the_bridge() -> None:
    """A raw output_config dict streams as JSON text, with its schema sent as the response_format."""
    output_config = {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object", "title": "City"}}}

    async def json_stream() -> AsyncIterator[ChatCompletionChunk]:
        for content, finish_reason in (('{"city_name": ', None), ('"Paris"}', "stop")):
            yield ChatCompletionChunk(
                id="chunk-1",
                model="test-model",
                created=0,
                object="chat.completion.chunk",
                choices=[ChunkChoice(index=0, delta=ChoiceDelta(content=content), finish_reason=finish_reason)],
            )

    provider = _openai_provider()
    provider._acompletion = AsyncMock(return_value=json_stream())

    result = await provider.amessages(
        model="test-model",
        messages=[{"role": "user", "content": "Capital of France?"}],
        max_tokens=128,
        output_format=output_config,
        stream=True,
    )
    assert not isinstance(result, (MessageResponse, ParsedMessage, ParsedBetaMessage))
    events = [event async for event in result]

    text = "".join(
        event.delta.text for event in events if event.type == "content_block_delta" and event.delta.type == "text_delta"
    )
    assert json.loads(text) == {"city_name": "Paris"}
    assert events[-1].type == "message_stop"
    completion_params = provider._acompletion.call_args.args[0]
    assert completion_params.stream is True
    assert completion_params.response_format == {
        "type": "json_schema",
        "json_schema": {"name": "City", "schema": {"type": "object", "title": "City"}},
    }


@pytest.mark.asyncio
async def test_amessages_parallel_tool_calls_rejection_names_the_anthropic_parameter() -> None:
    """A provider that rejects parallel_tool_calls must not name a parameter the caller never sent.

    The bridge synthesizes parallel_tool_calls out of Anthropic's tool_choice, so Gemini and
    Cohere raise for it on a Messages call whose caller only set disable_parallel_tool_use.
    The request still fails, since neither provider can honor sequential tool use, but the
    error names the field that was actually passed.
    """

    class RejectingProvider(AnyLLM):
        PROVIDER_NAME = "rejecting"

        @override
        async def _acompletion(self, params: CompletionParams, **kwargs: Any) -> Any:
            if params.parallel_tool_calls is not None:
                msg = "parallel_tool_calls"
                raise UnsupportedParameterError(msg, self.PROVIDER_NAME)
            return None

    provider = Mock(spec=RejectingProvider)
    provider.PROVIDER_NAME = "rejecting"
    provider._acompletion = RejectingProvider._acompletion.__get__(provider)

    params = MessagesParams(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=32,
        tools=[{"name": "t", "description": "d", "input_schema": {"type": "object"}}],
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
    )
    with pytest.raises(UnsupportedParameterError) as exc_info:
        await AnyLLM._amessages(provider, params)
    assert exc_info.value.parameter_name == "tool_choice.disable_parallel_tool_use"


@pytest.mark.asyncio
async def test_amessages_unrelated_unsupported_parameter_is_not_relabelled() -> None:
    """Only the synthesized parameter is renamed; every other rejection passes through."""

    provider = Mock(spec=AnyLLM)
    provider.PROVIDER_NAME = "rejecting"

    async def _acompletion(params: CompletionParams, **kwargs: Any) -> Any:
        msg = "seed"
        raise UnsupportedParameterError(msg, "rejecting")

    provider._acompletion = _acompletion

    params = MessagesParams(model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=32)
    with pytest.raises(UnsupportedParameterError) as exc_info:
        await AnyLLM._amessages(provider, params)
    assert exc_info.value.parameter_name == "seed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "sent"),
    [
        ("deepseek-ai/DeepSeek-V4.1-Flash", "high"),
        ("deepseek-ai/DeepSeek-V4-Pro", "high"),
        ("Qwen/Qwen3-235B-A22B", "medium"),
    ],
)
async def test_amessages_maps_effort_for_deepseek_v4_on_bridged_provider(model: str, sent: str) -> None:
    # The bridge calls _acompletion directly, so it maps the level the way acompletion does.
    provider = AnyLLM.create("nebius", api_key="sk-test")

    with (
        patch.object(provider, "_acompletion", new=AsyncMock(side_effect=RuntimeError("stop"))) as mock_acompletion,
        pytest.raises(RuntimeError, match="stop"),
    ):
        await provider.amessages(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
            output_format={"effort": "medium"},
        )

    assert mock_acompletion.call_args.args[0].reasoning_effort == sent
