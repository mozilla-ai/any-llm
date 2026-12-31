import json
import subprocess
import sys
import textwrap
import threading
from collections.abc import AsyncIterator, Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from inspect import signature
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import BaseModel, PrivateAttr, ValidationError
from typing_extensions import override

from any_llm import AnyLLM
from any_llm.api import acompletion, aresponses, completion, responses
from any_llm.constants import LLMProvider
from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.openai.openai import OpenaiProvider
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Choice,
    CompletionParams,
    Function,
    ParsedChatCompletion,
    Reasoning,
    ReasoningEffort,
    _private_without_raw,
    attach_raw_response,
    carry_raw_response,
)

_PYTHON_314_INCOMPATIBLE_PROVIDERS = {"voyage", "watsonx"}


def test_completion_params_exposes_prompt_cache_key() -> None:
    params = CompletionParams(
        model_id="gpt-5.6",
        messages=[{"role": "user", "content": "Hello"}],
        prompt_cache_key="tenant-1",
    )

    assert params.prompt_cache_key == "tenant-1"
    assert "prompt_cache_key" in CompletionParams.model_json_schema()["properties"]
    assert "prompt_cache_key" in signature(completion).parameters
    assert "prompt_cache_key" in signature(acompletion).parameters
    assert "prompt_cache_key" in signature(AnyLLM.completion).parameters
    assert "prompt_cache_key" in signature(AnyLLM.acompletion).parameters

    mock_provider = Mock()
    with patch("any_llm.any_llm.AnyLLM.create", return_value=mock_provider):
        completion(
            model="openai:gpt-5.6",
            messages=[{"role": "user", "content": "Hello"}],
            prompt_cache_key="tenant-1",
        )

    assert mock_provider.completion.call_args.kwargs["prompt_cache_key"] == "tenant-1"


def test_completion_params_exposes_service_tier() -> None:
    params = CompletionParams(
        model_id="gpt-5.6",
        messages=[{"role": "user", "content": "Hello"}],
        service_tier="flex",
    )

    assert params.service_tier == "flex"
    assert "service_tier" in CompletionParams.model_json_schema()["properties"]
    assert "service_tier" in signature(completion).parameters
    assert "service_tier" in signature(acompletion).parameters
    assert "service_tier" in signature(AnyLLM.completion).parameters
    assert "service_tier" in signature(AnyLLM.acompletion).parameters

    mock_provider = Mock()
    with patch("any_llm.any_llm.AnyLLM.create", return_value=mock_provider):
        completion(
            model="openai:gpt-5.6",
            messages=[{"role": "user", "content": "Hello"}],
            service_tier="flex",
        )

    assert mock_provider.completion.call_args.kwargs["service_tier"] == "flex"


def test_completion_exposes_timeout_parameter() -> None:
    assert "timeout" in signature(completion).parameters
    assert "timeout" in signature(acompletion).parameters
    assert "timeout" in signature(AnyLLM.completion).parameters
    assert "timeout" in signature(AnyLLM.acompletion).parameters


@pytest.mark.asyncio
async def test_acompletion_forwards_timeout_to_provider() -> None:
    # Through the public acompletion() helper: a set timeout reaches the provider, None is dropped.
    provider = AnyLLM.create("openai", api_key="sk-test")
    with (
        patch("any_llm.any_llm.AnyLLM.create", return_value=provider),
        patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac,
    ):
        await acompletion(model="openai:gpt-4", messages=[{"role": "user", "content": "Hi"}], timeout=600)
        assert mock_ac.call_args.kwargs.get("timeout") == 600

        mock_ac.reset_mock()
        await acompletion(model="openai:gpt-4", messages=[{"role": "user", "content": "Hi"}], timeout=None)
        assert "timeout" not in mock_ac.call_args.kwargs


def test_completion_forwards_timeout_to_provider_sync() -> None:
    # Through the public completion() helper on the synchronous non-streaming path.
    provider = AnyLLM.create("openai", api_key="sk-test")
    with (
        patch("any_llm.any_llm.AnyLLM.create", return_value=provider),
        patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac,
    ):
        completion(model="openai:gpt-4", messages=[{"role": "user", "content": "Hi"}], timeout=600, stream=False)

    assert mock_ac.call_args.kwargs.get("timeout") == 600


def test_completion_forwards_timeout_on_streaming_path() -> None:
    # The synchronous streaming path forwards timeout too; consume the iterator to drive the call.
    provider = AnyLLM.create("openai", api_key="sk-test")

    async def _empty_stream() -> AsyncIterator[Any]:
        if False:
            yield None

    with (
        patch("any_llm.any_llm.AnyLLM.create", return_value=provider),
        patch.object(provider, "_acompletion", new=AsyncMock(return_value=_empty_stream())) as mock_ac,
    ):
        stream = completion(
            model="openai:gpt-4", messages=[{"role": "user", "content": "Hi"}], timeout=600, stream=True
        )
        list(stream)

    assert mock_ac.call_args.kwargs.get("timeout") == 600


@pytest.mark.asyncio
async def test_acompletion_rejects_timeout_for_unsupported_provider() -> None:
    # A provider that declares no per-request timeout support rejects a caller-supplied timeout
    # centrally, before the request is built.
    provider = AnyLLM.create("openai", api_key="sk-test")
    provider.TIMEOUT_SUPPORT = "unsupported"
    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_ac,
        pytest.raises(UnsupportedParameterError, match="timeout"),
    ):
        await provider.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Hi"}],
            timeout=5,
        )

    mock_ac.assert_not_called()


@pytest.mark.asyncio
async def test_acompletion_rejects_prompt_cache_key_for_unsupported_provider() -> None:
    pytest.importorskip("boto3")
    from any_llm.providers.bedrock.bedrock import BedrockProvider

    client = Mock()
    provider = BedrockProvider(client=client)

    with pytest.raises(UnsupportedParameterError, match="prompt_cache_key"):
        await provider.acompletion(
            model="anthropic.claude-sonnet",
            messages=[{"role": "user", "content": "Hello"}],
            prompt_cache_key="tenant-1",
        )

    client.converse.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_n", [True, False])
@pytest.mark.parametrize("n", [None, 1])
async def test_acompletion_drops_default_n_for_every_provider(n: int | None, supports_n: bool) -> None:
    provider = AnyLLM.create("openai", api_key="sk-test")
    provider.SUPPORTS_COMPLETION_N = supports_n
    with patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac:
        await provider.acompletion(model="gpt-4", messages=[{"role": "user", "content": "Hi"}], n=n)

    assert mock_ac.call_args.args[0].n is None


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [2, 0, -1])
async def test_acompletion_rejects_n_for_provider_without_multiple_choices(n: int) -> None:
    provider = AnyLLM.create("openai", api_key="sk-test")
    provider.SUPPORTS_COMPLETION_N = False
    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_ac,
        pytest.raises(UnsupportedParameterError, match="'n' is not supported for openai") as exc_info,
    ):
        await provider.acompletion(model="gpt-4", messages=[{"role": "user", "content": "Hi"}], n=n)

    assert exc_info.value.parameter_name == "n"
    mock_ac.assert_not_called()


@pytest.mark.asyncio
async def test_acompletion_forwards_n_to_provider_with_multiple_choices() -> None:
    provider = OpenaiProvider(api_key="sk-test")
    assert provider.SUPPORTS_COMPLETION_N
    with patch.object(provider.client.chat.completions, "create", new=AsyncMock()) as mock_create:
        await provider.acompletion(model="gpt-4", messages=[{"role": "user", "content": "Hi"}], n=2)

    assert mock_create.call_args.kwargs["n"] == 2


def test_supports_completion_response_format_defaults_to_the_provider_flag() -> None:
    """A provider that does not answer per model answers with SUPPORTS_COMPLETION_RESPONSE_FORMAT for every model."""
    assert AnyLLM.get_provider_class("openai").supports_completion_response_format("gpt-5-nano") is True


@pytest.mark.parametrize("provider", ["inception", "llamafile", "minimax", "sagemaker", "zai"])
def test_providers_that_reject_response_format_say_so(provider: str) -> None:
    """Each of these raises UnsupportedParameterError for any completion carrying response_format."""
    assert AnyLLM.get_provider_class(provider).supports_completion_response_format("any-model") is False


def _signed_tool_call_message() -> ChatCompletionMessage:
    """An assistant turn with one tool call carrying gemini's thought_signature in extra_content."""
    return ChatCompletionMessage(
        role="assistant",
        content=None,
        reasoning=Reasoning(content="thinking"),
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_1",
                type="function",
                function=Function(name="get_weather", arguments='{"city": "Paris"}'),
                extra_content={"google": {"thought_signature": "c2ln"}},
            )
        ],
    )


@pytest.mark.asyncio
async def test_acompletion_replays_message_object_with_tool_call_extra_content() -> None:
    """A returned message appended to the history keeps its tool-call extra_content when dumped for replay."""
    provider = AnyLLM.create("openai", api_key="sk-test")
    with patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac:
        await provider.acompletion(
            model="gpt-4",
            messages=[{"role": "user", "content": "Weather in Paris?"}, _signed_tool_call_message()],
        )

    params = mock_ac.call_args.args[0]
    assert isinstance(params, CompletionParams)
    assert params.messages[1] == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                "extra_content": {"google": {"thought_signature": "c2ln"}},
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider_name", "sdk_module"), [("anthropic", "anthropic"), ("mistral", "mistralai")])
async def test_acompletion_replays_message_object_with_its_reasoning(provider_name: str, sdk_module: str) -> None:
    """A returned message appended to the history keeps its reasoning for a provider that rebuilds thinking from it."""
    pytest.importorskip(sdk_module)
    provider = AnyLLM.create(provider_name, api_key="test-key")
    with patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac:
        await provider.acompletion(
            model="model",
            messages=[{"role": "user", "content": "Weather in Paris?"}, _signed_tool_call_message()],
        )

    params = mock_ac.call_args.args[0]
    assert params.messages[1]["reasoning"] == "thinking"


def test_anthropic_replays_thinking_text_of_message_object() -> None:
    """The thinking block rebuilt from a replayed message object carries the text Claude returned, not ''."""
    pytest.importorskip("anthropic")
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        reasoning=Reasoning(content="Let me check the weather tool."),
        extra_content={"anthropic": {"signature": "sig-12345"}},
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="toolu_1", type="function", function=Function(name="get_weather", arguments='{"city": "Paris"}')
            )
        ],
    )
    provider = AnyLLM.create("anthropic", api_key="test-key")
    with patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac:
        provider.completion(model="claude-sonnet-4-6", messages=[{"role": "user", "content": "Weather?"}, message])

    _, converted = _convert_messages_for_anthropic(mock_ac.call_args.args[0].messages)
    assert converted[1]["content"][0] == {
        "type": "thinking",
        "thinking": "Let me check the weather tool.",
        "signature": "sig-12345",
    }


def test_mistral_replays_thinking_chunk_of_message_object() -> None:
    """The thinking chunk rebuilt from a replayed message object carries the text Mistral returned."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.utils import _patch_messages

    message = ChatCompletionMessage(
        role="assistant",
        content="It is sunny.",
        reasoning=Reasoning(content="Let me recall the forecast."),
        extra_content={"mistral": {"signature": "sig-abc"}},
    )
    provider = AnyLLM.create("mistral", api_key="test-key")
    with patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac:
        provider.completion(
            model="magistral-medium-latest", messages=[{"role": "user", "content": "Weather?"}, message]
        )

    patched = _patch_messages(mock_ac.call_args.args[0].messages)
    assert patched[1]["content"] == [
        {
            "type": "thinking",
            "thinking": [{"type": "text", "text": "Let me recall the forecast."}],
            "signature": "sig-abc",
        },
        {"type": "text", "text": "It is sunny."},
    ]


def test_chat_completion_message_tool_calls_validate_from_dicts() -> None:
    """Dicts still resolve by type: function → any-llm's extended type, custom → OpenAI's, no type → rejected."""
    message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "c2ln"}},
                },
                {"id": "call_2", "type": "custom", "custom": {"name": "c", "input": "raw"}},
            ],
        }
    )
    assert message.tool_calls is not None
    function_call, custom_call = message.tool_calls
    assert isinstance(function_call, ChatCompletionMessageFunctionToolCall)
    assert function_call.extra_content == {"google": {"thought_signature": "c2ln"}}
    assert not isinstance(custom_call, ChatCompletionMessageFunctionToolCall)
    assert custom_call.type == "custom"

    with pytest.raises(ValidationError):
        ChatCompletionMessage.model_validate(
            {"role": "assistant", "tool_calls": [{"id": "call_3", "function": {"name": "f", "arguments": "{}"}}]}
        )


def test_chat_completion_message_model_construct_resolves_tool_calls() -> None:
    """model_construct() reads the annotation without validating, so it must already be the any-llm union.

    Runs in a fresh interpreter on purpose. Pydantic repairs a forward reference in place the first
    time the model is validated, so once any earlier test in the process has validated a
    ChatCompletionMessage the annotation is already resolved and an in-process check stops guarding
    the declaration order it exists to protect.
    """
    script = textwrap.dedent(
        """
        from any_llm.types.completion import ChatCompletionMessage, ChatCompletionMessageFunctionToolCall

        message = ChatCompletionMessage.model_construct(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "c2ln"}},
                }
            ],
        )
        assert message.tool_calls is not None
        (tool_call,) = message.tool_calls
        assert isinstance(tool_call, ChatCompletionMessageFunctionToolCall), type(tool_call)
        assert tool_call.extra_content == {"google": {"thought_signature": "c2ln"}}
        """
    )

    # S603: the command is this interpreter plus a literal script, with no external input.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


def test_chat_completion_round_trips_tool_call_extra_content() -> None:
    """extra_content survives a JSON round trip and is absent from the dump when unset."""
    completion_response = ChatCompletion(
        id="id",
        model="m",
        created=1,
        object="chat.completion",
        choices=[Choice(index=0, finish_reason="tool_calls", message=_signed_tool_call_message())],
    )

    restored = ChatCompletion.model_validate_json(completion_response.model_dump_json())

    tool_calls = restored.choices[0].message.tool_calls
    assert tool_calls is not None
    assert isinstance(tool_calls[0], ChatCompletionMessageFunctionToolCall)
    assert tool_calls[0].extra_content == {"google": {"thought_signature": "c2ln"}}

    unsigned = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_1", type="function", function=Function(name="f", arguments="{}")
            )
        ],
    )
    assert "extra_content" not in unsigned.model_dump(exclude_none=True)["tool_calls"][0]


@pytest.mark.asyncio
async def test_acompletion_parameter_capture() -> None:
    """Test that acompletion correctly captures and passes all parameters."""
    mock_provider = Mock()
    mock_provider.acompletion = AsyncMock(return_value=Mock())

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        await acompletion(
            model="openai:gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
            tools=[{"type": "function", "function": {"name": "test"}}],
            temperature=0.7,
            max_tokens=100,
            stream=False,
            reasoning_effort="high",
            service_tier="flex",
            prompt_cache_key="tenant-1",
            api_key="sk-test-key-123",
            api_base="https://custom-openai.example.com/v1",
            custom_param="custom_value",
        )

        mock_create.assert_called_once_with(
            LLMProvider.OPENAI,
            api_key="sk-test-key-123",
            api_base="https://custom-openai.example.com/v1",
        )

        mock_provider.acompletion.assert_called_once()
        call_args = mock_provider.acompletion.call_args
        assert call_args.kwargs["model"] == "gpt-4"
        assert call_args.kwargs["messages"] == [{"role": "user", "content": "Hello"}]
        assert call_args.kwargs["tools"] == [{"type": "function", "function": {"name": "test"}}]
        assert call_args.kwargs["temperature"] == 0.7
        assert call_args.kwargs["max_tokens"] == 100
        assert call_args.kwargs["stream"] is False
        assert call_args.kwargs["reasoning_effort"] == "high"
        assert call_args.kwargs["service_tier"] == "flex"
        assert call_args.kwargs["prompt_cache_key"] == "tenant-1"
        assert call_args.kwargs["custom_param"] == "custom_value"


@pytest.mark.asyncio
async def test_aresponses_parameter_capture() -> None:
    """Test that aresponses correctly captures and passes all parameters."""
    mock_provider = Mock()
    mock_provider.aresponses = AsyncMock(return_value=Mock())

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        await aresponses(
            model="mistral:mistral-large",
            input_data="test input",
            tools=[{"type": "function", "function": {"name": "search"}}],
            temperature=0.5,
            stream=True,
            instructions="Be helpful",
            parallel_tool_calls=True,
            context_management=[{"type": "compaction", "compact_threshold": 200_000}],
            api_key="mistral-key-456",
            api_base="https://custom-mistral.example.com/v1",
            another_custom_param="another_value",
        )

        mock_create.assert_called_once_with(
            LLMProvider.MISTRAL,
            api_key="mistral-key-456",
            api_base="https://custom-mistral.example.com/v1",
        )

        mock_provider.aresponses.assert_called_once()
        call_args = mock_provider.aresponses.call_args
        assert call_args.kwargs["model"] == "mistral-large"
        assert call_args.kwargs["input_data"] == "test input"
        assert call_args.kwargs["tools"] == [{"type": "function", "function": {"name": "search"}}]
        assert call_args.kwargs["temperature"] == 0.5
        assert call_args.kwargs["stream"] is True
        assert call_args.kwargs["instructions"] == "Be helpful"
        assert call_args.kwargs["parallel_tool_calls"] is True
        assert call_args.kwargs["context_management"] == [{"type": "compaction", "compact_threshold": 200_000}]
        assert call_args.kwargs["another_custom_param"] == "another_value"


def test_responses_context_management_parameter_capture() -> None:
    """Test that the synchronous responses wrapper forwards context_management."""
    mock_provider = Mock()
    mock_provider.responses = Mock(return_value=Mock())

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider
        context_management = [{"type": "compaction", "compact_threshold": 200_000}]

        responses(
            model="openai:gpt-5.3-codex",
            input_data="Continue the coding task.",
            context_management=context_management,
            api_key="openai-key",
        )

        mock_create.assert_called_once_with(
            LLMProvider.OPENAI,
            api_key="openai-key",
            api_base=None,
        )
        assert mock_provider.responses.call_args.kwargs["context_management"] == context_management


@pytest.mark.asyncio
async def test_completion_invalid_model_format_no_slash() -> None:
    """Test completion raises ValueError for model without separator."""
    with pytest.raises(
        ValueError, match=r"Invalid model format. Expected 'provider:model' or 'provider/model', got 'gpt-4'"
    ):
        await acompletion("gpt-4", messages=[{"role": "user", "content": "Hello"}])


@pytest.mark.asyncio
async def test_completion_invalid_model_format_empty_provider() -> None:
    """Test completion raises ValueError for model with empty provider."""
    with pytest.raises(ValueError, match="Invalid model format"):
        await acompletion("/model", messages=[{"role": "user", "content": "Hello"}])


@pytest.mark.asyncio
async def test_completion_invalid_model_format_empty_model() -> None:
    """Test completion raises ValueError for model with empty model name."""
    with pytest.raises(ValueError, match="Invalid model format"):
        await acompletion("provider/", messages=[{"role": "user", "content": "Hello"}])


@pytest.mark.asyncio
async def test_completion_invalid_model_format_multiple_slashes() -> None:
    """Test completion handles multiple slashes correctly (should work - takes first split)."""
    mock_provider = Mock()
    mock_provider.acompletion = AsyncMock()

    with (
        patch("any_llm.any_llm.AnyLLM.split_model_provider") as mock_split,
        patch("any_llm.any_llm.AnyLLM.create") as mock_create,
    ):
        mock_split.return_value = (LLMProvider.OPENAI, "model/extra")
        mock_create.return_value = mock_provider

        await acompletion("openai/model/extra", messages=[{"role": "user", "content": "Hello"}])

        mock_provider.acompletion.assert_called_once()
        _, kwargs = mock_provider.acompletion.call_args
        assert kwargs["model"] == "model/extra"


@pytest.mark.asyncio
async def test_all_providers_can_be_loaded(provider: str) -> None:
    """Test that all supported providers can be loaded successfully.

    This test uses the provider fixture which iterates over all providers
    returned by AnyLLM.get_supported_providers(). It verifies that:
    1. Each provider can be imported and instantiated
    2. The created instance is actually a AnyLLM
    3. No ImportError or other exceptions are raised during loading

    This test will automatically include new providers when they're added
    without requiring any code changes.
    """
    kwargs: dict[str, Any] = {"api_key": "test_key"}
    if provider in ("azure", "azureopenai"):
        kwargs["api_base"] = "test_api_base"
    if provider == "bedrock":
        kwargs["region_name"] = "us-east-1"
    if provider == "sagemaker":
        pytest.skip("sagemaker requires AWS credentials on instantiation")
    if sys.version_info >= (3, 14) and provider in _PYTHON_314_INCOMPATIBLE_PROVIDERS:
        pytest.skip(f"{provider} is not compatible with Python 3.14+")
    if provider == "vertexai":
        kwargs["project"] = "test-project"
        kwargs["location"] = "test-location"
    if provider == "otari":
        kwargs["api_base"] = "http://127.0.0.1:8080"

    provider_instance = AnyLLM.create(provider, **kwargs)

    assert isinstance(provider_instance, AnyLLM), f"Provider {provider} did not create a valid AnyLLM instance"

    assert hasattr(provider_instance, "acompletion"), f"Provider {provider} does not have an acompletion method"
    assert callable(provider_instance._acompletion), f"Provider {provider} acompletion is not callable"


@pytest.mark.asyncio
async def test_all_providers_can_be_loaded_with_config(provider: str) -> None:
    """Test that all supported providers can be loaded with sample config parameters.

    This test verifies that providers can handle common configuration parameters
    like api_key and api_base without throwing errors during instantiation.
    """
    kwargs: dict[str, Any] = {"api_key": "test_key", "api_base": "https://test.example.com"}
    if provider == "bedrock":
        kwargs["region_name"] = "us-east-1"
    if provider == "vertexai":
        kwargs["project"] = "test-project"
        kwargs["location"] = "test-location"
    if provider == "sagemaker":
        pytest.skip("sagemaker requires AWS credentials on instantiation")
    if sys.version_info >= (3, 14) and provider in _PYTHON_314_INCOMPATIBLE_PROVIDERS:
        pytest.skip(f"{provider} is not compatible with Python 3.14+")

    provider_instance = AnyLLM.create(provider, **kwargs)

    assert isinstance(provider_instance, AnyLLM), (
        f"Provider {provider} did not create a valid AnyLLM instance with config"
    )


@pytest.mark.asyncio
async def test_provider_factory_can_create_all_supported_providers() -> None:
    """Test that AnyLLM can create instances of all providers it claims to support."""
    supported_providers = AnyLLM.get_supported_providers()

    for provider_name in supported_providers:
        kwargs: dict[str, Any] = {"api_key": "test_key"}
        if provider_name in ("azure", "azureopenai"):
            kwargs["api_base"] = "test_api_base"
        if provider_name == "azureanthropic":
            kwargs["resource"] = "test-resource"
        if provider_name == "bedrock":
            kwargs["region_name"] = "us-east-1"
        if provider_name == "vertexai":
            kwargs["project"] = "test-project"
            kwargs["location"] = "test-location"
        if provider_name == "vertexaianthropic":
            kwargs["project_id"] = "test-project"
        if provider_name == "sagemaker":
            continue
        if sys.version_info >= (3, 14) and provider_name in _PYTHON_314_INCOMPATIBLE_PROVIDERS:
            continue
        if provider_name == "otari":
            kwargs["api_base"] = "http://127.0.0.1:8080"
        provider_instance = AnyLLM.create(provider_name, **kwargs)

        assert isinstance(provider_instance, AnyLLM), f"Failed to create valid AnyLLM instance for {provider_name}"


class _ChatCompletionHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, so the connection stays in the client's pool

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        encoded = json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "test-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
                ],
            }
        ).encode()

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return


def test_sync_completion_can_be_called_repeatedly_on_one_provider() -> None:
    """Regression test for #1268.

    Each sync call used to run on its own event loop and close it, while the provider client kept
    the connection pool it built on the first loop. Reusing that pooled connection from the next
    call raised `RuntimeError: Event loop is closed`. This exercises the real OpenAI SDK, httpx and
    anyio against a local server, with no live provider or API key required.

    The calls happen on a worker thread so that no event loop is set for the thread, which is what
    the reported failure needed and what `asyncio.run` gives every Python version under test.
    Retries are disabled because the OpenAI SDK otherwise hides the failure by reconnecting, while
    SDKs that do not retry (such as Ollama's, in the report) surface it to the caller.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatCompletionHandler)
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    contents: list[str | None] = []
    errors: list[Exception] = []

    def call_twice() -> None:
        api_base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        provider = AnyLLM.create_openai_compatible(
            name="local-completion", api_base=api_base, api_key="test", max_retries=0
        )

        try:
            # A short message leaves a pooled connection behind; the long one reuses it.
            for content in ("hello", "c" * 300_000):
                response = provider.completion(
                    model="test-model",
                    messages=[{"role": "user", "content": content}],
                )
                assert isinstance(response, ChatCompletion)
                contents.append(response.choices[0].message.content)
        except Exception as exc:
            errors.append(exc)

    caller = threading.Thread(target=call_twice, daemon=True)
    caller.start()
    caller.join(timeout=30)

    try:
        assert not caller.is_alive()
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()

    assert errors == []
    assert contents == ["Hello", "Hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "requested", "sent"),
    [
        ("deepseek-ai/DeepSeek-V4.1-Flash", "medium", "high"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "minimal", "low"),
        ("deepseek/deepseek-v4.1-flash", "xhigh", "high"),
        ("deepseek-v4-1-flash", "low", "low"),
        ("accounts/fireworks/models/deepseek-v4p1-flash", "max", "max"),
        ("deepseek-v4.1-flash:thinking", "high", "high"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "auto", "auto"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", None, None),
        ("deepseek-ai/DeepSeek-V4-Pro", "medium", "high"),
        ("deepseek-v4-flash", "xhigh", "high"),
        ("deepseek-ai/DeepSeek-V4-Pro", "low", "low"),
        ("deepseek-v40-preview", "medium", "medium"),
        ("deepseek-ai/DeepSeek-V3.2", "medium", "medium"),
        ("gpt-5", "medium", "medium"),
    ],
)
async def test_acompletion_maps_reasoning_effort_for_deepseek_v4(
    model: str, requested: ReasoningEffort | None, sent: ReasoningEffort | None
) -> None:
    # Hosts serving DeepSeek V4 lack some levels; they map as DeepSeek's own API maps them.
    provider = AnyLLM.create("nebius", api_key="sk-test")
    with patch.object(provider, "_acompletion", new=AsyncMock(return_value=Mock(spec=ChatCompletion))) as mock_ac:
        await provider.acompletion(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            reasoning_effort=requested,
        )
    assert mock_ac.call_args.args[0].reasoning_effort == sent


def test_base_convert_completion_params_raises() -> None:
    """The base class default _convert_completion_params raises NotImplementedError."""
    params = CompletionParams(model_id="test-model", messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(NotImplementedError, match="Subclasses must implement"):
        AnyLLM._convert_completion_params(params)


def test_base_convert_completion_response_raises() -> None:
    """The base class default _convert_completion_response raises NotImplementedError."""
    with pytest.raises(NotImplementedError, match="Subclasses must implement"):
        AnyLLM._convert_completion_response({})


def test_base_convert_completion_chunk_response_raises() -> None:
    """The base class default _convert_completion_chunk_response raises NotImplementedError."""
    with pytest.raises(NotImplementedError, match="Subclasses must implement"):
        AnyLLM._convert_completion_chunk_response({})


_COMPLETION_PAYLOAD: dict[str, Any] = {
    "id": "chatcmpl-raw",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
}

_CHUNK_PAYLOAD: dict[str, Any] = {
    "id": "chatcmpl-raw",
    "object": "chat.completion.chunk",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
}


class _Marker:
    @override
    def __repr__(self) -> str:
        return "RAW_MARKER_9f3c"


class _OtherPrivate(BaseModel):
    _note: str = PrivateAttr(default="note")
    x: int = 1


def _completion() -> ChatCompletion:
    return ChatCompletion.model_validate(_COMPLETION_PAYLOAD)


def _chunk() -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(_CHUNK_PAYLOAD)


@pytest.mark.parametrize("build", [_completion, _chunk], ids=["completion", "chunk"])
def test_raw_response_defaults_to_none_and_stays_out_of_the_dump(
    build: Callable[[], ChatCompletion | ChatCompletionChunk],
) -> None:
    model = build()
    marker = _Marker()

    assert model.raw_response is None
    attach_raw_response(model, marker)

    assert model.raw_response is marker
    assert "raw_response" not in model.model_dump()
    assert "_raw_response" not in model.model_dump()
    dumped = model.model_dump_json()
    assert "raw_response" not in dumped
    assert "RAW_MARKER_9f3c" not in dumped
    rendered = repr(model)
    assert "RAW_MARKER_9f3c" not in rendered
    assert "_raw_response" not in rendered
    with pytest.raises(AttributeError):
        model.raw_response = object()


@pytest.mark.parametrize("model_cls", [ChatCompletion, ChatCompletionChunk], ids=["completion", "chunk"])
def test_raw_response_is_absent_from_json_schema(model_cls: type[ChatCompletion] | type[ChatCompletionChunk]) -> None:
    properties = model_cls.model_json_schema()["properties"]
    assert "raw_response" not in properties
    assert "_raw_response" not in properties


@pytest.mark.parametrize("build", [_completion, _chunk], ids=["completion", "chunk"])
def test_raw_response_is_ignored_by_equality_and_kept_by_model_copy(
    build: Callable[[], ChatCompletion | ChatCompletionChunk],
) -> None:
    left = build()
    right = build()
    first = object()
    second = object()

    assert left == right
    assert (left == object()) is False
    attach_raw_response(left, first)
    assert left == right
    assert left.raw_response is first
    assert right.raw_response is None
    attach_raw_response(right, second)
    assert left == right
    assert left.raw_response is first
    assert right.raw_response is second
    assert left.model_copy().raw_response is first
    assert left.model_copy(deep=True).raw_response is first

    class _ReadsRawDuringCompare:
        def __init__(self, model: ChatCompletion | ChatCompletionChunk) -> None:
            self._model = model
            self.seen: object | None = None

        @override
        def __eq__(self, other: object) -> bool:
            self.seen = self._model.raw_response
            # Dict equality calls this once. Record the other operand too.
            if isinstance(other, _ReadsRawDuringCompare):
                other.seen = other._model.raw_response
                return True
            return False

        __hash__ = None  # type: ignore[assignment]

    left_probe = _ReadsRawDuringCompare(left)
    right_probe = _ReadsRawDuringCompare(right)
    left.__pydantic_extra__ = {"vendor_trace": left_probe}
    right.__pydantic_extra__ = {"vendor_trace": right_probe}
    assert left == right
    assert left_probe.seen is first
    assert right_probe.seen is second
    assert left.raw_response is first
    assert right.raw_response is second

    compare_failed = "compare failed"

    class _RaisesOnCompare:
        @override
        def __eq__(self, other: object) -> bool:
            raise RuntimeError(compare_failed)

        __hash__ = None  # type: ignore[assignment]

    left.__pydantic_extra__ = {"vendor_trace": _RaisesOnCompare()}
    right.__pydantic_extra__ = {"vendor_trace": _RaisesOnCompare()}
    with pytest.raises(RuntimeError, match=compare_failed):
        assert left == right
    assert left.raw_response is first
    assert right.raw_response is second

    left.__pydantic_extra__ = None
    right.__pydantic_extra__ = None
    right.model = "other-model"
    assert left != right
    assert left.raw_response is first
    assert right.raw_response is second
    assert left != _OtherPrivate()
    assert left.raw_response is first


def test_carry_raw_response_survives_parsed_validation() -> None:
    source = _completion()
    sdk = object()
    attach_raw_response(source, sdk)
    dropped: ParsedChatCompletion[Any] = ParsedChatCompletion.model_validate(source, from_attributes=True)
    assert dropped.raw_response is None

    carry_raw_response(source, dropped)
    assert dropped.raw_response is sdk
    other: ParsedChatCompletion[Any] = ParsedChatCompletion.model_validate(source, from_attributes=True)
    attach_raw_response(other, object())
    assert dropped == other


def test_private_without_raw_keeps_other_private_keys() -> None:
    assert _private_without_raw(None) is None
    assert _private_without_raw({"other": 1}) == {"other": 1}
    assert _private_without_raw({"_raw_response": object(), "other": 1}) == {"other": 1}
    assert _private_without_raw({"_raw_response": object()}) is None


def test_raw_response_does_not_hide_extra_field_differences() -> None:
    left = ChatCompletion.model_validate({**_COMPLETION_PAYLOAD, "vendor_trace": "a"})
    right = ChatCompletion.model_validate({**_COMPLETION_PAYLOAD, "vendor_trace": "b"})
    sdk = object()
    attach_raw_response(left, sdk)
    attach_raw_response(right, sdk)

    assert left != right
