import asyncio
import base64
import io
import json
import wave
from collections.abc import AsyncIterator
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from google.genai import types
from google.oauth2.credentials import Credentials
from pydantic import BaseModel, ConfigDict

from any_llm.exceptions import (
    ContentFilterFinishReasonError,
    InvalidRequestError,
    LengthFinishReasonError,
    ProviderError,
    UnsupportedParameterError,
)
from any_llm.providers.gemini import GeminiProvider
from any_llm.providers.gemini.base import GoogleProvider, _convert_reasoning_effort
from any_llm.providers.gemini.utils import (
    _convert_messages,
    _convert_models_list,
    _convert_response_to_response_dict,
    _convert_tool_spec,
    _create_openai_chunk_from_google_chunk,
    _has_additional_properties,
    _has_type_unions,
    _map_finish_reason,
    _pending_function_response_parts,
    _supports_multimodal_function_responses,
)
from any_llm.providers.vertexai import VertexaiProvider
from any_llm.types.audio import AudioSpeechParams
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    CompletionParams,
    CompletionTokensDetails,
    Function,
    PromptTokensDetails,
    ReasoningEffort,
    ServerToolUsage,
)
from any_llm.types.messages import MessagesParams
from any_llm.utils.messages_compat import messages_params_to_completion_params
from any_llm.utils.redirects import async_request_hook, request_hook

TEST_IMAGE_BYTES = b"test-image-bytes"
TEST_PDF_BYTES = b"%PDF-1.4\ntest"
TEST_AUDIO_BYTES = b"RIFF-test-audio"


class StructuredAnswer(BaseModel):
    answer: str


class StrictStructuredAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str


class NestedStrictStructuredAnswer(BaseModel):
    nested: StrictStructuredAnswer


def _make_gemini_response(
    parts: list[types.Part] | None, finish_reason: types.FinishReason | None
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=parts, role="model") if parts is not None else None,
                finish_reason=finish_reason,
            )
        ]
    )


def _make_gemini_prompt_block(block_reason: types.BlockedReason) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=None,
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block_reason),
    )


@contextmanager
def mock_gemini_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.gemini.gemini.genai.Client") as mock_genai,
        patch("any_llm.providers.gemini.base._convert_response_to_response_dict") as mock_convert_response,
        patch.dict("os.environ", {"GOOGLE_PROJECT_ID": "test-project", "GOOGLE_REGION": "us-central1"}),
    ):
        mock_convert_response.return_value = {
            "id": "google_genai_response",
            "model": "gemini/genai",
            "created": 0,
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok", "tool_calls": None},
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

        # Set up the async method properly
        mock_client = mock_genai.return_value
        mock_client.aio.models.generate_content = AsyncMock()

        yield mock_genai


@pytest.mark.parametrize("env_var", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_gemini_initialization_with_env_var_api_key(env_var: str) -> None:
    """Test that the provider initializes correctly with API key from environment variable."""
    with patch.dict("os.environ", {env_var: "env-api-key"}, clear=True):
        provider = GeminiProvider()
        assert provider.client._api_client.api_key == "env-api-key"


def test_gemini_api_base_passed_to_client() -> None:
    """Test that api_base is forwarded to genai.Client via http_options."""
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", api_base="https://custom.endpoint.com")
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert "http_options" in call_kwargs
        assert call_kwargs["http_options"].base_url == "https://custom.endpoint.com"


def test_gemini_pins_v1beta_when_no_version_is_named() -> None:
    """google-genai 3 defaults to v1, which lacks preview models, so the provider keeps v1beta."""
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key")
        call_kwargs = mock_client.call_args[1]
        assert call_kwargs["http_options"].api_version == "v1beta"
        assert call_kwargs["http_options"].base_url is None


def test_gemini_keeps_the_version_the_caller_names() -> None:
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", http_options={"api_version": "v1"})
        assert mock_client.call_args[1]["http_options"].api_version == "v1"


def test_gemini_leaves_the_version_to_the_sdk_environment_variable() -> None:
    with (
        patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client,
        patch.dict("os.environ", {"GOOGLE_GENAI_API_VERSION": "v1alpha"}),
    ):
        GeminiProvider(api_key="test-key")
        assert mock_client.call_args[1]["http_options"].api_version is None


def test_gemini_api_base_does_not_override_explicit_http_options() -> None:
    """Test that explicit http_options with base_url takes precedence over api_base."""
    from google.genai import types as genai_types

    explicit_options = genai_types.HttpOptions(base_url="https://explicit.endpoint.com")
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", api_base="https://custom.endpoint.com", http_options=explicit_options)
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert call_kwargs["http_options"].base_url == "https://explicit.endpoint.com"


def test_gemini_api_base_fills_http_options_without_base_url() -> None:
    """Test that api_base fills in base_url on HttpOptions that has no base_url set."""
    from google.genai import types as genai_types

    options = genai_types.HttpOptions(timeout=30000)
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", api_base="https://custom.endpoint.com", http_options=options)
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert call_kwargs["http_options"].base_url == "https://custom.endpoint.com"


def test_gemini_api_base_with_dict_http_options() -> None:
    """Test that api_base fills in base_url when http_options is a dict without base_url."""
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", api_base="https://custom.endpoint.com", http_options={"timeout": 30})
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert call_kwargs["http_options"].base_url == "https://custom.endpoint.com"
        assert call_kwargs["http_options"].timeout == 30


def test_gemini_api_base_env_var() -> None:
    """Test that GOOGLE_GEMINI_BASE_URL env var is used when api_base is not provided."""
    with (
        patch.dict("os.environ", {"GEMINI_API_KEY": "test-key", "GOOGLE_GEMINI_BASE_URL": "https://env.endpoint.com"}),
        patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client,
    ):
        GeminiProvider()
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert "http_options" in call_kwargs
        assert call_kwargs["http_options"].base_url == "https://env.endpoint.com"


@pytest.mark.asyncio
async def test_completion_with_system_instruction() -> None:
    """Test that completion works correctly with system_instruction."""
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]
        contents = call_kwargs["contents"]

        assert len(contents) == 1
        assert generation_config.system_instruction == "You are a helpful assistant"


@pytest.mark.asyncio
async def test_completion_with_only_system_messages_sends_them_as_the_user_turn() -> None:
    """A request of system messages alone still sends contents, which Gemini requires."""
    messages = [
        {"role": "system", "content": "Classify this conversation."},
        {"role": "system", "content": "Answer in JSON."},
    ]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(CompletionParams(model_id="gemini-pro", messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        contents = call_kwargs["contents"]

        assert len(contents) == 1
        assert contents[0].role == "user"
        assert contents[0].parts[0].text == "Classify this conversation.\nAnswer in JSON."
        assert call_kwargs["config"].system_instruction is None


@pytest.mark.asyncio
async def test_completion_treats_developer_messages_as_system_instruction() -> None:
    """OpenAI's developer role is the system role under a newer name, so its text is kept."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "developer", "content": "Answer in JSON."},
        {"role": "user", "content": "Hello"},
    ]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(CompletionParams(model_id="gemini-pro", messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args

        assert call_kwargs["config"].system_instruction == "You are a helpful assistant\nAnswer in JSON."
        assert len(call_kwargs["contents"]) == 1


@pytest.mark.asyncio
async def test_completion_with_only_system_and_developer_messages_sends_them_as_the_user_turn() -> None:
    messages = [
        {"role": "system", "content": "Classify this conversation."},
        {"role": "developer", "content": "Answer in JSON."},
    ]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(CompletionParams(model_id="gemini-pro", messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        contents = call_kwargs["contents"]

        assert len(contents) == 1
        assert contents[0].role == "user"
        assert contents[0].parts[0].text == "Classify this conversation.\nAnswer in JSON."
        assert call_kwargs["config"].system_instruction is None


@pytest.mark.asyncio
async def test_completion_with_content_list() -> None:
    """Test that completion works correctly with content in list format."""
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        contents = call_kwargs["contents"]

        assert contents[0].parts[0].text == "Hello"


@pytest.mark.asyncio
async def test_completion_with_images() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    image_b64 = base64.b64encode(TEST_IMAGE_BYTES).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in these images?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            ],
        }
    ]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        contents = call_kwargs["contents"]

        assert contents[0].parts[0].text == "What is in these images?"
        assert contents[0].parts[1].file_data is not None
        assert contents[0].parts[1].file_data.file_uri == "https://example.com/a.png"
        assert contents[0].parts[1].file_data.mime_type == "image/png"
        assert contents[0].parts[2].inline_data is not None
        assert contents[0].parts[2].inline_data.mime_type == "image/jpeg"
        assert contents[0].parts[2].inline_data.data == TEST_IMAGE_BYTES


@pytest.mark.asyncio
async def test_completion_with_pdf() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    pdf_b64 = base64.b64encode(TEST_PDF_BYTES).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this PDF"},
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": f"data:application/pdf;base64,{pdf_b64}",
                    },
                },
            ],
        }
    ]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        contents = call_kwargs["contents"]

        assert contents[0].parts[1].inline_data is not None
        assert contents[0].parts[1].inline_data.mime_type == "application/pdf"
        assert contents[0].parts[1].inline_data.data == TEST_PDF_BYTES


@pytest.mark.parametrize(
    ("tool_choice", "expected_mode"),
    [
        ("auto", "AUTO"),
        ("required", "ANY"),
    ],
)
@pytest.mark.asyncio
async def test_completion_with_tool_choice_auto(tool_choice: str, expected_mode: str) -> None:
    """Test that completion correctly processes tool_choice='auto'."""
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, tool_choice=tool_choice))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.tool_config.function_calling_config.mode.value == expected_mode


@pytest.mark.asyncio
async def test_completion_with_tool_choice_none_disables_function_calling() -> None:
    """tool_choice='none' must map to Gemini's NONE mode instead of raising."""
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=messages, tool_choice="none"),
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.tool_config.function_calling_config.mode.value == "NONE"


@pytest.mark.asyncio
async def test_completion_with_named_function_tool_choice() -> None:
    """The OpenAI named-function tool_choice must force that function via allowed_function_names."""
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="gemini-pro",
                messages=messages,
                tool_choice={"type": "function", "function": {"name": "get_weather"}},
            ),
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        function_calling_config = call_kwargs["config"].tool_config.function_calling_config

        assert function_calling_config.mode.value == "ANY"
        assert function_calling_config.allowed_function_names == ["get_weather"]


@pytest.mark.asyncio
async def test_completion_with_allowed_tools_tool_choice() -> None:
    """A required allowed_tools choice must forward every listed name in ANY mode."""
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="gemini-pro",
                messages=messages,
                tool_choice={
                    "type": "allowed_tools",
                    "allowed_tools": {
                        "mode": "required",
                        "tools": [
                            {"type": "function", "function": {"name": "get_weather"}},
                            {"type": "function", "function": {"name": "get_time"}},
                        ],
                    },
                },
            ),
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        function_calling_config = call_kwargs["config"].tool_config.function_calling_config

        assert function_calling_config.mode.value == "ANY"
        assert function_calling_config.allowed_function_names == ["get_weather", "get_time"]


@pytest.mark.parametrize(
    "tool_choice",
    [
        "sometimes",
        {"type": "custom", "custom": {"name": "get_weather"}},
        {"type": "function"},
        {"type": "function", "function": {"name": 1}},
        # Gemini honors allowed_function_names only in ANY mode, so "auto" cannot be expressed.
        {
            "type": "allowed_tools",
            "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "get_weather"}}]},
        },
        {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "required"}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": None}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": 1}},
        {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "required",
                "tools": [{"type": "function", "function": {"name": "get_weather"}}, "get_time"],
            },
        },
        {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "required",
                "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                    {"type": "function", "function": {"name": ""}},
                ],
            },
        },
        {
            "type": "allowed_tools",
            "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": 1}}]},
        },
        {
            "type": "allowed_tools",
            "allowed_tools": {"mode": "required", "tools": [{"type": "custom", "function": {"name": "get_weather"}}]},
        },
    ],
)
@pytest.mark.asyncio
async def test_completion_with_unsupported_tool_choice_raises(tool_choice: str | dict[str, Any]) -> None:
    """Unrecognized tool_choice values report the offending value rather than leaking a KeyError."""
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider():
        provider = GeminiProvider(api_key="test-api-key")
        with pytest.raises(UnsupportedParameterError, match="tool_choice"):
            await provider._acompletion(
                CompletionParams(model_id="gemini-pro", messages=messages, tool_choice=tool_choice),
            )


@pytest.mark.asyncio
async def test_completion_without_tool_choice() -> None:
    """Test that completion works correctly without tool_choice."""
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.tool_config is None


@pytest.mark.asyncio
async def test_completion_with_dataclass_response_format() -> None:
    """Test that dataclass response_format is converted to JSON schema for Gemini."""
    from dataclasses import dataclass

    @dataclass
    class TestOutput:
        name: str
        value: int

    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, response_format=TestOutput))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.response_mime_type == "application/json"
        assert isinstance(generation_config.response_schema, dict)
        assert "properties" in generation_config.response_schema
        assert "name" in generation_config.response_schema["properties"]
        assert "value" in generation_config.response_schema["properties"]


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "object", "additionalProperties": False}, True),
        ({"type": "object", "properties": {"a": {"type": "object", "additionalProperties": False}}}, True),
        ({"anyOf": [{"type": "null"}, {"type": "object", "additionalProperties": False}]}, True),
        ({"type": "object", "properties": {"a": {"type": "string"}}}, False),
        ("not-a-schema", False),
    ],
)
def test_has_additional_properties(schema: Any, expected: bool) -> None:
    assert _has_additional_properties(schema) is expected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": ["string", "null"]}, True),
        ({"type": "object", "properties": {"a": {"type": ["string", "null"]}}}, True),
        # The union that matters in practice sits inside array items, which the
        # OpenAPI path copies verbatim into types.Schema.
        (
            {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"a": {"type": ["string", "null"]}}},
                    }
                },
            },
            True,
        ),
        # A single-element list is still a list and still unrepresentable.
        ({"type": ["string"]}, True),
        # Lists that are not type declarations must not trigger the routing.
        ({"type": "object", "required": ["a", "b"], "properties": {"a": {"type": "string"}}}, False),
        ({"type": "string", "enum": ["a", "b"]}, False),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, False),
        ({"anyOf": [{"type": ["string", "null"]}]}, True),
        ("not-a-schema", False),
    ],
)
def test_has_type_unions(schema: Any, expected: bool) -> None:
    assert _has_type_unions(schema) is expected


def test_convert_tool_spec_type_union_routes_through_json_schema() -> None:
    """A nullable field written as ``{"type": ["string", "null"]}`` must not be reshaped.

    ``types.Schema.type`` is a single ``types.Type`` enum, so the OpenAPI path serializes
    the list into a field that cannot hold it and Gemini answers 400. The union survives
    only through ``parameters_json_schema``.
    """
    raw_params = {
        "type": "object",
        "properties": {
            "candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "category": {"type": "string", "enum": ["preference", "fact"]},
                        "valid_from_date": {"type": ["string", "null"]},
                    },
                    "required": ["content", "category"],
                },
            }
        },
        "required": ["candidates"],
    }
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "submit_candidates",
                "description": "Submit candidates.",
                "parameters": raw_params,
            },
        }
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


def test_convert_tool_spec_keyword_types_schema_refuses_routes_through_json_schema() -> None:
    """A nested schema with a keyword ``types.Schema`` does not model must not fail the request.

    Claude Code's tools carry ``exclusiveMinimum`` inside an array's ``items``, which the OpenAPI
    path copies verbatim into ``types.Schema`` and pydantic refuses as an extra input.
    """
    raw_params = {
        "type": "object",
        "properties": {
            "assets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "viewport": {
                            "type": "object",
                            "properties": {"width": {"type": "number", "exclusiveMinimum": 0}},
                        }
                    },
                },
            }
        },
        "required": ["assets"],
    }
    openai_tools = [
        {"type": "function", "function": {"name": "render", "description": "Render.", "parameters": raw_params}}
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


def test_convert_tool_spec_additional_properties_routes_through_json_schema() -> None:
    """``types.Schema`` serializes a nested ``additionalProperties`` as ``additional_properties``, a 400."""
    raw_params = {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                    "additionalProperties": False,
                },
            }
        },
        "required": ["edits"],
    }
    openai_tools = [
        {"type": "function", "function": {"name": "edit", "description": "Edit.", "parameters": raw_params}}
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


@pytest.mark.parametrize(
    "param_schema",
    [
        {"type": "object", "additionalProperties": {"type": "integer"}},
        {"type": "object", "additionalProperties": False},
        {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
    ],
)
def test_convert_tool_spec_direct_parameter_keywords_route_through_json_schema(
    param_schema: dict[str, Any],
) -> None:
    raw_params = {"type": "object", "properties": {"value": param_schema}, "required": ["value"]}
    openai_tools = [{"type": "function", "function": {"name": "f", "description": "F.", "parameters": raw_params}}]

    tools = _convert_tool_spec(openai_tools, "gemini")

    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


def test_convert_tool_spec_top_level_additional_properties_routes_through_json_schema() -> None:
    raw_params = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }
    openai_tools = [
        {"type": "function", "function": {"name": "search", "description": "Search.", "parameters": raw_params}}
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


def test_convert_tool_spec_malformed_schema_is_refused_before_the_request() -> None:
    """Only keywords ``types.Schema`` does not model go out raw; a malformed shape is the caller's error."""
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "render",
                "description": "Render.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "assets": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"w": {"type": "number"}}, "required": "w"},
                        }
                    },
                },
            },
        }
    ]

    with pytest.raises(InvalidRequestError, match="'render' has an invalid parameters schema"):
        _convert_tool_spec(openai_tools, "gemini")


def test_convert_tool_spec_without_type_unions_still_uses_openapi_path() -> None:
    """The reshaping path is unchanged for schemas types.Schema can represent."""
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Echo a word.",
                "parameters": {
                    "type": "object",
                    "properties": {"word": {"type": "string"}},
                    "required": ["word"],
                },
            },
        }
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters_json_schema is None
    assert decl.parameters is not None


@pytest.mark.asyncio
async def test_completion_with_strict_pydantic_response_format_uses_json_schema() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                response_format=StrictStructuredAnswer,
            )
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.response_mime_type == "application/json"
        assert generation_config.response_schema is None
        assert generation_config.response_json_schema["additionalProperties"] is False


@pytest.mark.asyncio
async def test_completion_with_nested_strict_pydantic_response_format_uses_json_schema() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                response_format=NestedStrictStructuredAnswer,
            )
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.response_mime_type == "application/json"
        assert generation_config.response_schema is None
        assert (
            generation_config.response_json_schema["$defs"]["StrictStructuredAnswer"]["additionalProperties"] is False
        )


@pytest.mark.asyncio
async def test_completion_with_dict_json_schema_response_format() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]
    expected_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "value": {"type": "integer"},
        },
        "required": ["name", "value"],
        "additionalProperties": False,
    }
    response_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": "TestOutput",
            "schema": expected_schema,
        },
    }

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, response_format=response_format)
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.response_mime_type == "application/json"
        assert generation_config.response_schema is None
        assert generation_config.response_json_schema == expected_schema


@pytest.mark.asyncio
async def test_completion_with_json_object_response_format() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                response_format={"type": "json_object"},
            )
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.response_mime_type == "application/json"
        assert generation_config.response_schema is None


@pytest.mark.asyncio
async def test_completion_with_text_response_format_is_no_op() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                response_format={"type": "text"},
            )
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.response_mime_type is None
        assert generation_config.response_schema is None


@pytest.mark.asyncio
async def test_completion_with_unsupported_dict_response_format_raises() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider():
        provider = GeminiProvider(api_key=api_key)
        with pytest.raises(ValueError, match="Unsupported response_format type: unsupported"):
            await provider._acompletion(
                CompletionParams(
                    model_id=model,
                    messages=messages,
                    response_format={"type": "unsupported"},
                )
            )


@pytest.mark.asyncio
async def test_stream_with_response_format_passes_generation_config() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]
    expected_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "value": {"type": "integer"},
        },
        "required": ["name", "value"],
        "additionalProperties": False,
    }
    response_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": "TestOutput",
            "schema": expected_schema,
        },
    }

    with mock_gemini_provider() as mock_genai:
        mock_genai.return_value.aio.models.generate_content_stream = AsyncMock()
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                stream=True,
                response_format=response_format,
            )
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content_stream.call_args
        generation_config = call_kwargs["config"]

    assert call_kwargs["model"] == model
    assert generation_config.response_mime_type == "application/json"
    assert generation_config.response_schema is None
    assert generation_config.response_json_schema == expected_schema


@pytest.mark.asyncio
async def test_completion_with_parallel_tool_calls_raises() -> None:
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_gemini_provider():
        provider = GeminiProvider(api_key=api_key)
        with pytest.raises(UnsupportedParameterError):
            await provider._acompletion(
                CompletionParams(
                    model_id=model,
                    messages=messages,
                    parallel_tool_calls=True,
                )
            )


@pytest.mark.asyncio
async def test_completion_inside_agent_loop(agent_loop_messages: list[dict[str, Any]]) -> None:
    api_key = "test-api-key"
    model = "gemini-pro"

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=agent_loop_messages))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args

        contents = call_kwargs["contents"]
        assert len(contents) == 3
        assert contents[0].role == "user"
        assert contents[1].role == "model"
        assert contents[2].role == "user"


@pytest.mark.parametrize(
    ("model_id", "reasoning_effort", "expected"),
    [
        ("gemini-helium", "minimal", {"includeThoughts": True, "thinkingLevel": "MINIMAL"}),
        ("gemini-helium", "low", {"includeThoughts": True, "thinkingLevel": "LOW"}),
        ("gemini-helium", "medium", {"includeThoughts": True, "thinkingLevel": "MEDIUM"}),
        ("gemini-helium", "high", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("gemini-helium", "xhigh", {"includeThoughts": True, "thinkingLevel": "XHIGH"}),
        ("gemini-helium", "max", {"includeThoughts": True, "thinkingLevel": "XHIGH"}),
        ("gemini-4-hydrogen", "low", {"includeThoughts": True, "thinkingLevel": "LOW"}),
        ("gemini-4-hydrogen", "xhigh", {"includeThoughts": True, "thinkingLevel": "XHIGH"}),
        ("gemini-4-hydrogen", "max", {"includeThoughts": True, "thinkingLevel": "XHIGH"}),
        ("gemini-4-neon", "xhigh", {"includeThoughts": True, "thinkingLevel": "XHIGH"}),
        ("gemini-4-neon", "medium", {"includeThoughts": True, "thinkingLevel": "MEDIUM"}),
        ("gemini-4-carbon", "xhigh", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("gemini-4-argon", "max", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("gemini-4-hydrogen-custom", "xhigh", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        (
            "projects/p/locations/l/publishers/google/models/gemini-4-hydrogen",
            "xhigh",
            {"includeThoughts": True, "thinkingLevel": "XHIGH"},
        ),
        ("gemini-3.8-flash", "low", {"includeThoughts": True, "thinkingLevel": "LOW"}),
        ("gemini-3.7-flash", "medium", {"includeThoughts": True, "thinkingLevel": "MEDIUM"}),
        ("gemini-3.6-flash", "minimal", {"includeThoughts": True, "thinkingLevel": "MINIMAL"}),
        ("gemini-3.5-flash", "high", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("gemini-3.5-flash-lite", "minimal", {"includeThoughts": True, "thinkingLevel": "MINIMAL"}),
        ("gemini-3.1-flash-lite", "medium", {"includeThoughts": True, "thinkingLevel": "MEDIUM"}),
        ("models/gemini-3.1-pro-preview", "minimal", {"includeThoughts": True, "thinkingLevel": "LOW"}),
        ("gemini-3.1-flash-image", "minimal", {"includeThoughts": True, "thinkingLevel": "MINIMAL"}),
        ("gemini-3.1-flash-lite-image", "high", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("gemini-3-flash-preview", "minimal", {"includeThoughts": True, "thinkingLevel": "MINIMAL"}),
        ("gemini-2.5-flash", "none", {"thinkingBudget": 0}),
        ("gemini-2.5-flash", "minimal", {"includeThoughts": True, "thinkingBudget": 1024}),
        ("gemini-2.5-flash", "low", {"includeThoughts": True, "thinkingBudget": 1024}),
        ("gemini-2.5-flash-lite", "none", {"thinkingBudget": 0}),
        ("gemini-2.5-flash-lite", "minimal", {"includeThoughts": True, "thinkingBudget": 1024}),
        ("gemini-2.5-flash-lite", "medium", {"includeThoughts": True, "thinkingBudget": 8192}),
        ("gemini-2.5-pro", "minimal", {"includeThoughts": True, "thinkingBudget": 1024}),
        ("gemini-2.5-pro", "high", {"includeThoughts": True, "thinkingBudget": 24576}),
        ("gemini-2.5-pro", "xhigh", {"includeThoughts": True, "thinkingBudget": 32768}),
        ("gemini-2.5-flash", "max", {"includeThoughts": True, "thinkingBudget": 24576}),
        ("gemini-2.5-flash-lite", "xhigh", {"includeThoughts": True, "thinkingBudget": 24576}),
        ("gemini-3.8-flash", "xhigh", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("-001", "minimal", {"includeThoughts": True, "thinkingBudget": 1024}),
        ("custom-gemini-model", "minimal", {"includeThoughts": True, "thinkingBudget": 1024}),
        ("gemini-3.1-custom", "high", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("models/gemini-3.10-flash-preview-202609", "max", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("gemini-3.8-flash-custom", "minimal", {"includeThoughts": True, "thinkingLevel": "MINIMAL"}),
        (
            "projects/p/locations/l/publishers/google/models/gemini-3.8-flash-001",
            "low",
            {"includeThoughts": True, "thinkingLevel": "LOW"},
        ),
    ],
)
def test_gemini_reasoning_effort_matches_documented_thinking_config(
    model_id: str,
    reasoning_effort: ReasoningEffort,
    expected: dict[str, object],
) -> None:
    result = GoogleProvider._convert_completion_params(
        CompletionParams(
            model_id=model_id, messages=[{"role": "user", "content": "Hello"}], reasoning_effort=reasoning_effort
        ),
        provider_name="gemini",
    )

    config = result["config"].model_dump(by_alias=True, exclude_none=True)
    assert config["thinkingConfig"] == expected


@pytest.mark.parametrize(
    ("model_id", "reasoning_effort"),
    [
        ("gemini-4-hydrogen", "minimal"),
        ("gemini-4-neon", "minimal"),
        ("gemini-4-carbon", "minimal"),
        ("gemini-4-argon", "minimal"),
        ("gemini-4-hydrogen", "none"),
        ("gemini-helium", "none"),
        ("gemini-3.8-flash", "minimal"),
        ("gemini-3.1-flash-image", "low"),
        ("gemini-3.1-flash-lite-image", "low"),
        ("gemini-3.8-flash-001", "minimal"),
        ("gemini-3.8-flash", "none"),
        ("gemini-3.1-flash-image", "none"),
        ("gemini-2.5-pro", "none"),
    ],
)
def test_gemini_rejects_undocumented_reasoning_effort(
    model_id: str,
    reasoning_effort: ReasoningEffort,
) -> None:
    with pytest.raises(UnsupportedParameterError) as exc_info:
        GoogleProvider._convert_completion_params(
            CompletionParams(
                model_id=model_id,
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,
            ),
            provider_name="gemini",
        )

    assert str(exc_info.value) == (
        "[gemini] 'reasoning_effort' is not supported for gemini.\n"
        f"'{reasoning_effort}' is not available for model '{model_id}'."
    )


def test_gemini_invalid_reasoning_effort_error_identifies_model_and_effort() -> None:
    reasoning_effort = cast("ReasoningEffort", "invalid")

    with pytest.raises(UnsupportedParameterError) as exc_info:
        _convert_reasoning_effort("custom-gemini-model", reasoning_effort, "gemini")

    assert str(exc_info.value) == (
        "[gemini] 'reasoning_effort' is not supported for gemini.\n"
        "'invalid' is not available for model 'custom-gemini-model'."
    )


@pytest.mark.parametrize(
    ("reasoning_effort", "expected"),
    [(None, None), ("auto", None)],
)
def test_gemini_preserves_default_thinking_config_wire_behavior(
    reasoning_effort: ReasoningEffort | None, expected: dict[str, object] | None
) -> None:
    result = GoogleProvider._convert_completion_params(
        CompletionParams(
            model_id="gemini-3.8-flash",
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort=reasoning_effort,
        ),
        provider_name="gemini",
    )

    config = result["config"].model_dump(by_alias=True, exclude_none=True)
    assert config.get("thinkingConfig") == expected


@pytest.mark.parametrize(
    ("model_id", "reasoning_effort", "expected"),
    [
        ("gemini-4-hydrogen", "xhigh", {"include_thoughts": True, "thinking_level": "XHIGH"}),
        ("gemini-3.8-flash", "high", {"include_thoughts": True, "thinking_level": "HIGH"}),
        ("gemini-2.5-flash", "none", {"thinking_budget": 0}),
    ],
)
@pytest.mark.asyncio
async def test_gemini_reasoning_effort_reaches_official_sdk_wire(
    model_id: str,
    reasoning_effort: ReasoningEffort,
    expected: dict[str, object],
) -> None:
    requests: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "ok"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    provider = GeminiProvider(
        api_key="test-api-key",
        http_options=types.HttpOptions(
            async_client_args={"transport": httpx.MockTransport(handler)},
        ),
    )
    await provider._acompletion(
        CompletionParams(
            model_id=model_id,
            messages=[{"role": "user", "content": "Hello"}],
            reasoning_effort=reasoning_effort,
        )
    )
    await provider.client.aio.aclose()

    assert requests[0]["generationConfig"] == {"thinkingConfig": expected}


def _gemini_sse_provider(provider_name: str, *responses: dict[str, object]) -> GoogleProvider:
    body = "".join(f"data: {json.dumps(response)}\n\n" for response in responses)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":streamGenerateContent")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    http_options = types.HttpOptions(httpx_async_client=http_client)
    if provider_name == "vertexai":
        return VertexaiProvider(
            project="test-project",
            location="us-central1",
            credentials=Credentials("test-token"),  # type: ignore[no-untyped-call]
            http_options=http_options,
        )
    return GeminiProvider(api_key="test-api-key", http_options=http_options)


@pytest.mark.parametrize("provider_name", ["gemini", "vertexai"])
@pytest.mark.parametrize("finish_reason", [None, "FINISH_REASON_UNSPECIFIED"])
@pytest.mark.asyncio
async def test_gemini_incomplete_stream_yields_partial_text_then_raises(
    provider_name: str, finish_reason: str | None
) -> None:
    candidate: dict[str, object] = {"content": {"parts": [{"text": "partial"}], "role": "model"}}
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    provider = _gemini_sse_provider(provider_name, {"candidates": [candidate]})

    try:
        stream = await provider.acompletion(
            model="gemini-2.5-flash", messages=[{"role": "user", "content": "Hi"}], stream=True
        )

        partial = await anext(stream)
        assert partial.choices[0].delta.content == "partial"
        assert partial.choices[0].finish_reason is None
        with pytest.raises(ProviderError, match="stream ended before the provider sent a finish reason"):
            await anext(stream)
    finally:
        await provider.client.aio.aclose()


@pytest.mark.parametrize("provider_name", ["gemini", "vertexai"])
@pytest.mark.parametrize(
    ("terminal", "expected_finish_reason"),
    [
        ({"candidates": [{"finishReason": "STOP"}]}, "stop"),
        ({"candidates": [{"finishReason": "OTHER"}]}, None),
        ({"promptFeedback": {"blockReason": "SAFETY"}}, "content_filter"),
    ],
)
@pytest.mark.asyncio
async def test_gemini_terminal_stream_still_yields_later_usage(
    provider_name: str, terminal: dict[str, object], expected_finish_reason: str | None
) -> None:
    provider = _gemini_sse_provider(
        provider_name, terminal, {"usageMetadata": {"promptTokenCount": 2, "totalTokenCount": 2}}
    )

    try:
        stream = await provider.acompletion(
            model="gemini-2.5-flash", messages=[{"role": "user", "content": "Hi"}], stream=True
        )
        chunks = [chunk async for chunk in stream]
    finally:
        await provider.client.aio.aclose()

    terminal_chunk, usage_chunk = chunks
    assert terminal_chunk.choices[0].finish_reason == expected_finish_reason
    assert usage_chunk.usage is not None
    assert usage_chunk.usage.total_tokens == 2


@pytest.mark.asyncio
async def test_completion_with_max_tokens_conversion() -> None:
    """Test that max_tokens parameter gets converted to max_output_tokens."""
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]
    max_tokens = 100

    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, max_tokens=max_tokens))

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]

        assert generation_config.max_output_tokens == max_tokens


def test_convert_response_single_tool_call() -> None:
    """Test conversion of Google response with a single tool call to OpenAI format."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()
    mock_response.candidates[0].content.parts = [Mock()]

    mock_function_call = Mock(id=None)
    mock_function_call.name = "search_web"
    mock_function_call.args = {"query": "test query", "limit": 5}

    mock_response.candidates[0].content.parts[0].function_call = mock_function_call
    mock_response.candidates[0].content.parts[0].thought = None
    mock_response.candidates[0].content.parts[0].text = None

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=15,
        total_token_count=25,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]

    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] is None
    assert choice["finish_reason"] == "tool_calls"
    assert choice["index"] == 0

    tool_calls = choice["message"]["tool_calls"]
    assert len(tool_calls) == 1

    tool_call = tool_calls[0]
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == "search_web"
    assert tool_call["function"]["arguments"] == '{"query": "test query", "limit": 5}'
    assert tool_call["id"].startswith("call_")


def test_convert_response_multiple_parallel_tool_calls() -> None:
    """Test conversion of Google response with multiple parallel tool calls to OpenAI format."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call_1 = Mock(id=None)
    mock_function_call_1.name = "search_web"
    mock_function_call_1.args = {"query": "test query"}

    mock_function_call_2 = Mock(id=None)
    mock_function_call_2.name = "get_weather"
    mock_function_call_2.args = {"location": "New York"}

    mock_function_call_3 = Mock(id=None)
    mock_function_call_3.name = "calculate"
    mock_function_call_3.args = {"expression": "2+2"}

    mock_part_1 = Mock()
    mock_part_1.function_call = mock_function_call_1
    mock_part_1.thought = None
    mock_part_1.text = None

    mock_part_2 = Mock()
    mock_part_2.function_call = mock_function_call_2
    mock_part_2.thought = None
    mock_part_2.text = None

    mock_part_3 = Mock()
    mock_part_3.function_call = mock_function_call_3
    mock_part_3.thought = None
    mock_part_3.text = None

    mock_response.candidates[0].content.parts = [mock_part_1, mock_part_2, mock_part_3]

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=20,
        candidates_token_count=30,
        total_token_count=50,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]

    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] is None
    assert choice["finish_reason"] == "tool_calls"
    assert choice["index"] == 0

    tool_calls = choice["message"]["tool_calls"]
    assert len(tool_calls) == 3

    assert tool_calls[0]["function"]["name"] == "search_web"
    assert tool_calls[0]["function"]["arguments"] == '{"query": "test query"}'

    assert tool_calls[1]["function"]["name"] == "get_weather"
    assert tool_calls[1]["function"]["arguments"] == '{"location": "New York"}'

    assert tool_calls[2]["function"]["name"] == "calculate"
    assert tool_calls[2]["function"]["arguments"] == '{"expression": "2+2"}'

    tool_call_ids = [tc["id"] for tc in tool_calls]
    assert len(set(tool_call_ids)) == 3


def test_gemini_function_call_id_round_trips_to_the_request() -> None:
    """Gemini 3 maps each result to its call by id, so the ids it issued come back, with results in call order."""
    response = _make_gemini_response(
        [
            types.Part(function_call=types.FunctionCall(id="fc_1", name="get_price", args={"ticker": "ACME"})),
            types.Part(function_call=types.FunctionCall(id="fc_2", name="get_price", args={"ticker": "GLOBEX"})),
        ],
        types.FinishReason.STOP,
    )
    streamed = _create_openai_chunk_from_google_chunk(response).choices[0].delta.tool_calls
    assert [tool_call.id for tool_call in streamed or []] == ["fc_1", "fc_2"]

    message = _convert_response_to_response_dict(response)["choices"][0]["message"]
    reversed_results = [
        {"role": "tool", "tool_call_id": "fc_2", "content": '{"price": 842.1}'},
        {"role": "tool", "tool_call_id": "fc_1", "content": '{"price": 137.25}'},
    ]
    contents, _ = _convert_messages([message, *reversed_results])

    assert _wire_ids(contents) == (["fc_1", "fc_2"], ["fc_1", "fc_2"])
    assert _wire_results(contents) == [{"price": 137.25}, {"price": 842.1}]


def _id_less_tool_call_ids(response: types.GenerateContentResponse) -> list[str]:
    message = _convert_response_to_response_dict(response)["choices"][0]["message"]
    chunk = _create_openai_chunk_from_google_chunk(response)
    return [tool_call["id"] for tool_call in message["tool_calls"]] + [
        tool_call.id or "" for tool_call in chunk.choices[0].delta.tool_calls or []
    ]


def test_tool_call_without_a_gemini_id_gets_an_id_from_its_response() -> None:
    """Older models send no id; one minted from the response repeats on reconversion and differs across responses."""
    parts = [types.Part(function_call=types.FunctionCall(name="get_price", args={}))]
    first = _make_gemini_response(parts, types.FinishReason.STOP)
    first.response_id = "resp_a"
    second = _make_gemini_response(parts, types.FinishReason.STOP)
    second.response_id = "resp_b"

    assert _id_less_tool_call_ids(first) == ["call_anyllm_resp_a_0", "call_anyllm_resp_a_0"]
    assert _id_less_tool_call_ids(second) == ["call_anyllm_resp_b_0", "call_anyllm_resp_b_0"]


def test_tool_call_without_a_gemini_id_or_response_id_gets_a_random_id() -> None:
    response = _make_gemini_response(
        [types.Part(function_call=types.FunctionCall(name="get_price", args={}))], types.FinishReason.STOP
    )

    ids = _id_less_tool_call_ids(response) + _id_less_tool_call_ids(response)

    assert len(set(ids)) == 4, ids
    assert all(tool_call_id.startswith("call_anyllm_") for tool_call_id in ids)


def _wire_ids(contents: list[types.Content]) -> tuple[list[str | None], list[str | None]]:
    """The ids sent on function calls and on function responses, in request order."""
    parts = [part for content in contents for part in content.parts or []]
    return (
        [part.function_call.id for part in parts if part.function_call],
        [part.function_response.id for part in parts if part.function_response],
    )


def _wire_results(contents: list[types.Content]) -> list[dict[str, Any] | None]:
    parts = [part for content in contents for part in content.parts or []]
    return [part.function_response.response for part in parts if part.function_response]


def _assistant_calls(*ids: str | None) -> dict[str, Any]:
    tool_calls = []
    for n, tool_call_id in enumerate(ids):
        tool_call: dict[str, Any] = {"type": "function", "function": {"name": f"tool_{n}", "arguments": "{}"}}
        if tool_call_id is not None:
            tool_call["id"] = tool_call_id
        tool_calls.append(tool_call)
    return {"role": "assistant", "content": None, "tool_calls": tool_calls}


def test_minted_tool_call_ids_are_not_sent_and_results_follow_call_order() -> None:
    """Gemini never issued a minted id, so it pairs these results by position: they must be in call order."""
    messages = [
        _assistant_calls("call_anyllm_resp_a_0", "call_anyllm_resp_a_1"),
        {"role": "tool", "tool_call_id": "call_anyllm_resp_a_1", "content": '{"price": 842.1}'},
        {"role": "tool", "tool_call_id": "call_anyllm_resp_a_0", "content": '{"price": 137.25}'},
    ]

    contents, _ = _convert_messages(messages)

    assert _wire_ids(contents) == ([None, None], [None, None])
    assert _wire_results(contents) == [{"price": 137.25}, {"price": 842.1}]
    assert [part.function_response.name for part in contents[1].parts or [] if part.function_response] == [
        "tool_0",
        "tool_1",
    ]


def test_tool_call_ids_shared_across_turns_are_not_sent() -> None:
    """Ids from older any-llm versions repeat across turns, so they would pair ambiguously."""
    messages = [
        _assistant_calls("call_123_0"),
        {"role": "tool", "tool_call_id": "call_123_0", "content": "sunny"},
        _assistant_calls("call_123_0", "toolu_1"),
        {"role": "tool", "tool_call_id": "call_123_0", "content": "rainy"},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "windy"},
    ]

    contents, _ = _convert_messages(messages)

    assert _wire_ids(contents) == ([None, None, "toolu_1"], [None, None, "toolu_1"])


def test_empty_or_missing_tool_call_ids_are_not_sent() -> None:
    messages = [
        _assistant_calls("", None),
        {"role": "tool", "tool_call_id": "", "content": "first"},
        {"role": "tool", "content": "second"},
    ]

    contents, _ = _convert_messages(messages)

    assert _wire_ids(contents) == ([None, None], [None, None])
    assert _wire_results(contents) == [{"result": "first"}, {"result": "second"}]


def test_tool_result_id_matching_no_call_of_the_latest_turn_is_not_sent() -> None:
    """A result whose id matches no call Gemini was sent would not pair, so it falls back to position."""
    messages = [
        _assistant_calls("fc_1"),
        {"role": "tool", "tool_call_id": "rewritten_by_proxy", "content": "late"},
        {"role": "tool", "tool_call_id": "fc_1", "content": "on time"},
    ]

    contents, _ = _convert_messages(messages)

    assert _wire_ids(contents) == (["fc_1"], ["fc_1", None])
    assert _wire_results(contents) == [{"result": "on time"}, {"result": "late"}]


@pytest.mark.parametrize(
    ("gemini_finish_reason", "expected_mapped_reason"),
    [
        (types.FinishReason.STOP, "stop"),
        (types.FinishReason.MAX_TOKENS, "length"),
        (types.FinishReason.SAFETY, "content_filter"),
        (types.FinishReason.RECITATION, "content_filter"),
        (types.FinishReason.PROHIBITED_CONTENT, "content_filter"),
        (types.FinishReason.BLOCKLIST, "content_filter"),
        (types.FinishReason.SPII, "content_filter"),
        (types.FinishReason.IMAGE_SAFETY, "content_filter"),
        (types.FinishReason.IMAGE_PROHIBITED_CONTENT, "content_filter"),
        (types.FinishReason.IMAGE_RECITATION, "content_filter"),
        (types.FinishReason.OTHER, None),
        (None, None),
    ],
)
def test_map_finish_reason(gemini_finish_reason: types.FinishReason | None, expected_mapped_reason: str | None) -> None:
    assert _map_finish_reason(gemini_finish_reason) == expected_mapped_reason


@pytest.mark.parametrize(
    ("gemini_finish_reason", "expected_finish_reason"),
    [
        (types.FinishReason.STOP, "stop"),
        (types.FinishReason.MAX_TOKENS, "length"),
        (types.FinishReason.SAFETY, "content_filter"),
        (types.FinishReason.OTHER, "stop"),
        (None, "stop"),
    ],
)
def test_convert_response_maps_finish_reason(
    gemini_finish_reason: types.FinishReason | None, expected_finish_reason: str
) -> None:
    response = _make_gemini_response([types.Part(text="Hello")], gemini_finish_reason)

    response_dict = _convert_response_to_response_dict(response)

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]
    assert choice["finish_reason"] == expected_finish_reason
    assert choice["message"]["content"] == "Hello"
    assert choice["message"]["refusal"] == (
        "Response blocked by Gemini content filtering." if expected_finish_reason == "content_filter" else None
    )


@pytest.mark.parametrize(
    ("gemini_finish_reason", "expected_finish_reason"),
    [
        (types.FinishReason.MAX_TOKENS, "length"),
        (types.FinishReason.SAFETY, "content_filter"),
        (types.FinishReason.STOP, "tool_calls"),
        (None, "tool_calls"),
    ],
)
def test_convert_response_truncation_and_filtering_override_tool_calls(
    gemini_finish_reason: types.FinishReason | None, expected_finish_reason: str
) -> None:
    response = _make_gemini_response(
        [types.Part(function_call=types.FunctionCall(name="search_web", args={"query": "test"}))],
        gemini_finish_reason,
    )

    response_dict = _convert_response_to_response_dict(response)

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]
    assert choice["finish_reason"] == expected_finish_reason
    assert len(choice["message"]["tool_calls"]) == 1


def test_convert_response_emits_choice_for_reasoning_only_truncation() -> None:
    """A thinking model can spend the whole max_output_tokens budget on reasoning; the terminal
    reason must still be visible to callers instead of an empty choices list."""
    response = _make_gemini_response(
        [types.Part(text="internal reasoning", thought=True)], types.FinishReason.MAX_TOKENS
    )

    response_dict = _convert_response_to_response_dict(response)

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] is None
    assert choice["message"]["reasoning"] == "internal reasoning"


def test_convert_response_accumulates_multiple_reasoning_parts() -> None:
    response = _make_gemini_response(
        [
            types.Part(text="First thought. ", thought=True),
            types.Part(text="Second thought.", thought=True),
            types.Part(text="The answer."),
        ],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    message = response_dict["choices"][0]["message"]
    assert message["reasoning"] == "First thought. Second thought."
    assert message["content"] == "The answer."


def test_convert_response_keeps_reasoning_none_for_textless_thought_part() -> None:
    """A thought part can carry only a thought_signature; that must not turn reasoning into an
    empty Reasoning object, matching the streaming converter."""
    response = _make_gemini_response(
        [
            types.Part(thought=True, thought_signature=b"sig"),
            types.Part(text="The answer."),
        ],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    message = response_dict["choices"][0]["message"]
    assert message["reasoning"] is None
    assert message["content"] == "The answer."


def test_convert_response_accumulates_multiple_text_parts() -> None:
    response = _make_gemini_response(
        [types.Part(text="Hello "), types.Part(text="world.")],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    message = response_dict["choices"][0]["message"]
    assert message["content"] == "Hello world."
    assert message["reasoning"] is None


def test_convert_response_keeps_text_alongside_function_call() -> None:
    """A turn that speaks and then calls a tool reports both, as the streaming converter already does."""
    response = _make_gemini_response(
        [
            types.Part(text="I will look up the weather in Paris."),
            types.Part(function_call=types.FunctionCall(name="get_weather", args={"location": "Paris"})),
        ],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    message = response_dict["choices"][0]["message"]
    assert message["content"] == "I will look up the weather in Paris."
    assert [tool_call["function"]["name"] for tool_call in message["tool_calls"]] == ["get_weather"]
    assert response_dict["choices"][0]["finish_reason"] == "tool_calls"


def test_convert_response_skips_parts_without_text_or_function_call() -> None:
    """A candidate can mix in parts that carry neither text nor a tool call, e.g. inline image
    data; those must not disturb the accumulated text."""
    response = _make_gemini_response(
        [
            types.Part(inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG")),
            types.Part(text="Described."),
        ],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    message = response_dict["choices"][0]["message"]
    assert message["content"] == "Described."
    assert message["tool_calls"] is None
    assert message["images"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="


def test_convert_response_emits_choice_for_image_only_response() -> None:
    response = _make_gemini_response(
        [types.Part(inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG"))],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    assert len(response_dict["choices"]) == 1
    message = response_dict["choices"][0]["message"]
    assert message["content"] is None
    assert message["images"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="


@pytest.mark.parametrize(
    "blob",
    [
        types.Blob(mime_type="image/png", data=b""),
        types.Blob(mime_type="image/png", data=None),
        types.Blob(mime_type=None, data=b"data"),
        types.Blob(mime_type="application/pdf", data=b"data"),
    ],
)
def test_convert_response_skips_inline_data_without_image_payload(blob: types.Blob) -> None:
    response = _make_gemini_response([types.Part(inline_data=blob)], types.FinishReason.STOP)

    response_dict = _convert_response_to_response_dict(response)

    assert response_dict["choices"] == []


def test_streaming_completion_with_inline_image() -> None:
    response = _make_gemini_response(
        [types.Part(inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG"))],
        types.FinishReason.STOP,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    images = chunk.choices[0].delta.images
    assert images is not None
    assert images[0].image_url.url == "data:image/png;base64,iVBORw=="


def test_convert_response_preserves_inline_audio() -> None:
    response = _make_gemini_response(
        [
            types.Part(text="Here is the audio."),
            types.Part(inline_data=types.Blob(mime_type="audio/wav", data=b"WAVE")),
        ],
        types.FinishReason.STOP,
    )

    result = GoogleProvider._convert_completion_response(
        (_convert_response_to_response_dict(response), "gemini-2.5-flash")
    )

    assert result.choices[0].message.audio is not None
    assert result.choices[0].message.audio.data == "V0FWRQ=="
    assert result.choices[0].message.audio.transcript == "Here is the audio."


def test_convert_response_emits_choice_for_audio_only_response() -> None:
    response = _make_gemini_response(
        [types.Part(inline_data=types.Blob(mime_type="audio/wav", data=b"WAVE"))],
        types.FinishReason.STOP,
    )

    response_dict = _convert_response_to_response_dict(response)

    assert len(response_dict["choices"]) == 1
    message = response_dict["choices"][0]["message"]
    assert message["content"] is None
    assert message["audio"]["data"] == "V0FWRQ=="


def test_streaming_completion_with_inline_audio() -> None:
    response = _make_gemini_response(
        [
            types.Part(text="Here is the audio."),
            types.Part(inline_data=types.Blob(mime_type="audio/wav", data=b"WAVE")),
        ],
        types.FinishReason.STOP,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.choices[0].delta.audio is not None
    assert chunk.choices[0].delta.audio.data == "V0FWRQ=="
    assert chunk.choices[0].delta.audio.transcript == "Here is the audio."


def test_streaming_completion_emits_choice_for_audio_only_response() -> None:
    response = _make_gemini_response(
        [types.Part(inline_data=types.Blob(mime_type="audio/wav", data=b"WAVE"))],
        types.FinishReason.STOP,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.choices[0].delta.audio is not None
    assert chunk.choices[0].delta.audio.data == "V0FWRQ=="


def _wav_fields(wav: bytes) -> tuple[bytes, int, int, bytes]:
    """Return the RIFF tag, sample rate, data length, and payload from a WAV file."""
    return wav[:4], int.from_bytes(wav[24:28], "little"), int.from_bytes(wav[40:44], "little"), wav[44:]


@pytest.mark.parametrize("rate", [24000, 16000])
def test_convert_response_wraps_pcm_audio_as_wav(rate: int) -> None:
    """Complete Gemini TTS responses expose all PCM parts as a playable WAV."""
    mime_type = f"audio/L16;codec=pcm;rate={rate}"
    response = _make_gemini_response(
        [
            types.Part(inline_data=types.Blob(mime_type=mime_type, data=b"\x01\x02")),
            types.Part(inline_data=types.Blob(mime_type=mime_type, data=b"\x03\x04")),
        ],
        types.FinishReason.STOP,
    )

    result = GoogleProvider._convert_completion_response(
        (_convert_response_to_response_dict(response), "gemini-2.5-flash-preview-tts")
    )

    audio = result.choices[0].message.audio
    assert audio is not None
    assert _wav_fields(base64.b64decode(audio.data)) == (b"RIFF", rate, 4, b"\x01\x02\x03\x04")
    assert result.choices[0].message.content is None
    assert result.choices[0].finish_reason == "stop"


def test_streaming_completion_keeps_pcm_audio_raw() -> None:
    """Streaming Gemini TTS parts stay raw and are joined in their original order."""
    mime_type = "audio/L16;codec=pcm;rate=24000"
    response = _make_gemini_response(
        [
            types.Part(inline_data=types.Blob(mime_type=mime_type, data=b"\x01\x02")),
            types.Part(inline_data=types.Blob(mime_type=mime_type, data=b"\x03\x04")),
        ],
        types.FinishReason.STOP,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    audio = chunk.choices[0].delta.audio
    assert audio is not None
    assert audio.data is not None
    assert base64.b64decode(audio.data) == b"\x01\x02\x03\x04"


def test_convert_response_skips_empty_audio_blob() -> None:
    """Empty inline audio must not create an otherwise empty completion choice."""
    response = _make_gemini_response(
        [types.Part(inline_data=types.Blob(mime_type="audio/L16;codec=pcm;rate=24000", data=b""))],
        types.FinishReason.STOP,
    )

    assert _convert_response_to_response_dict(response)["choices"] == []


def test_convert_response_emits_choice_for_filtered_response_without_content() -> None:
    response_dict = _convert_response_to_response_dict(_make_gemini_response(None, types.FinishReason.SAFETY))

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]
    assert choice["finish_reason"] == "content_filter"
    assert choice["message"]["content"] is None
    assert choice["message"]["refusal"] == "Response blocked by Gemini content filtering."


@pytest.mark.parametrize(
    "block_reason",
    [reason for reason in types.BlockedReason if reason is not types.BlockedReason.BLOCKED_REASON_UNSPECIFIED],
)
def test_convert_response_maps_prompt_block_to_content_filter(block_reason: types.BlockedReason) -> None:
    response_dict = _convert_response_to_response_dict(_make_gemini_prompt_block(block_reason))

    assert len(response_dict["choices"]) == 1
    choice = response_dict["choices"][0]
    assert choice["finish_reason"] == "content_filter"
    assert choice["message"]["content"] is None
    assert choice["message"]["refusal"] == "Response blocked by Gemini content filtering."


@pytest.mark.parametrize("candidates", [None, []])
@pytest.mark.parametrize(
    "prompt_feedback",
    [
        None,
        types.GenerateContentResponsePromptFeedback(),
        types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.BLOCKED_REASON_UNSPECIFIED),
    ],
)
def test_convert_response_without_candidates_raises_provider_error(
    candidates: list[types.Candidate] | None,
    prompt_feedback: types.GenerateContentResponsePromptFeedback | None,
) -> None:
    response = types.GenerateContentResponse(
        candidates=candidates,
        prompt_feedback=prompt_feedback,
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=12),
        response_id="resp-123",
        model_version="gemini-test",
    )

    with (
        patch("any_llm.providers.gemini.utils.logger") as mock_logger,
        pytest.raises(ProviderError, match="returned no candidates") as exc_info,
    ):
        _convert_response_to_response_dict(response)

    assert exc_info.value.provider_name is None
    mock_logger.debug.assert_called_once()
    _, response_id, model_version, logged_feedback, logged_usage = mock_logger.debug.call_args.args
    assert response_id == "resp-123"
    assert model_version == "gemini-test"
    assert logged_feedback == (prompt_feedback.model_dump_json(exclude_none=True) if prompt_feedback else None)
    assert logged_usage == '{"prompt_token_count":12}'


@pytest.mark.parametrize("provider_class", [GeminiProvider, VertexaiProvider])
@pytest.mark.asyncio
async def test_google_completion_without_candidates_raises_provider_error(provider_class: type[GoogleProvider]) -> None:
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        mock_client.return_value.aio.models.generate_content = AsyncMock(return_value=types.GenerateContentResponse())
        provider = provider_class(api_key="test-key")

        with pytest.raises(ProviderError, match="returned no candidates") as exc_info:
            await provider.acompletion(model="test-model", messages=[{"role": "user", "content": "Hello"}])

    assert exc_info.value.provider_name == provider_class.PROVIDER_NAME


def test_google_provider_preserves_prompt_block_as_refusal() -> None:
    response_dict = _convert_response_to_response_dict(_make_gemini_prompt_block(types.BlockedReason.SAFETY))

    result = GoogleProvider._convert_completion_response((response_dict, "gemini-3.5-flash"))

    assert result.choices[0].finish_reason == "content_filter"
    assert result.choices[0].message.refusal == "Response blocked by Gemini content filtering."


def test_google_provider_preserves_images_on_completion_message() -> None:
    response_dict = _convert_response_to_response_dict(
        _make_gemini_response(
            [types.Part(inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG"))],
            types.FinishReason.STOP,
        )
    )

    result = GoogleProvider._convert_completion_response((response_dict, "gemini-2.5-flash-image"))

    assert result.choices[0].message.images is not None
    assert result.choices[0].message.images[0].image_url.url == "data:image/png;base64,iVBORw=="


def test_convert_response_keeps_an_empty_text_answer() -> None:
    """Gemini 3 answers a conversation ending on an assistant turn with one empty text part and STOP.

    That is an answer, so it is a choice with empty content, as OpenAI-compatible APIs return it,
    not a response without choices.
    """
    response = _make_gemini_response([types.Part(text="")], types.FinishReason.STOP)

    response_dict = _convert_response_to_response_dict(response)

    assert len(response_dict["choices"]) == 1
    assert response_dict["choices"][0]["message"]["content"] == ""
    assert response_dict["choices"][0]["finish_reason"] == "stop"


def test_convert_response_without_content_and_terminal_reason_has_no_choices() -> None:
    response_dict = _convert_response_to_response_dict(_make_gemini_response(None, types.FinishReason.STOP))

    assert response_dict["choices"] == []


def test_convert_tool_spec_basic_mapping() -> None:
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search things",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The query"},
                        # Array without items → should default items to {"type": "string"}
                        "opts": {"type": "array"},
                        # Array with items → should be preserved
                        "count_list": {"type": "array", "items": {"type": "integer"}},
                        # Enum should be preserved
                        "mode": {"type": "string", "enum": ["a", "b"]},
                        "config": {"type": "object"},
                    },
                    "required": ["query"],
                },
            },
        }
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    assert len(tools) == 1
    assert tools[0].function_declarations[0].name == "search"  # type: ignore[index]
    assert tools[0].function_declarations[0].description == "Search things"  # type: ignore[index]
    assert tools[0].function_declarations[0].parameters.type == "OBJECT"  # type: ignore[index, union-attr]
    assert tools[0].function_declarations[0].parameters.properties["query"].type == "STRING"  # type: ignore[union-attr, index]
    assert tools[0].function_declarations[0].parameters.properties["opts"].type == "ARRAY"  # type: ignore[union-attr, index]
    assert tools[0].function_declarations[0].parameters.properties["count_list"].type == "ARRAY"  # type: ignore[union-attr, index]
    assert tools[0].function_declarations[0].parameters.properties["mode"].type == "STRING"  # type: ignore[union-attr, index]
    assert tools[0].function_declarations[0].parameters.properties["config"].type == "OBJECT"  # type: ignore[union-attr, index]


def test_convert_tool_spec_none_parameters() -> None:
    """Regression: parameters=None must not raise 'NoneType' object is not subscriptable."""
    tools = _convert_tool_spec([{"type": "function", "function": {"name": "ping", "parameters": None}}], "gemini")
    assert len(tools) == 1
    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.name == "ping"
    assert decl.parameters.properties == {}  # type: ignore[union-attr]
    assert decl.parameters.required == []  # type: ignore[union-attr]


def test_convert_tool_spec_parameters_missing_properties() -> None:
    """Regression: parameters without a 'properties' key must not raise KeyError."""
    tools = _convert_tool_spec(
        [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}], "gemini"
    )
    assert len(tools) == 1
    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters.properties == {}  # type: ignore[union-attr]


def test_convert_tool_spec_json_schema_with_defs_and_refs() -> None:
    """Regression for #1094: JSON Schema with $defs/$ref must route through parameters_json_schema.

    google.genai.types.Schema rejects $ref/$defs (Pydantic extra_forbidden). The SDK exposes
    FunctionDeclaration.parameters_json_schema for raw JSON Schema input; ref-bearing schemas
    must use that field instead of the reshaped `parameters=types.Schema(...)` path.
    """
    raw_params = {
        "$defs": {
            "Param": {
                "properties": {
                    "content": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "description": "A content.",
                        "title": "Content",
                    },
                    "content2": {"description": "An other content", "title": "Content2", "type": "string"},
                },
                "required": ["content", "content2"],
                "title": "Param",
                "type": "object",
                "additionalProperties": False,
            }
        },
        "properties": {
            "param": {
                "description": "A mock param.",
                "items": {"$ref": "#/$defs/Param"},
                "type": "array",
            }
        },
        "required": ["param"],
        "type": "object",
        "additionalProperties": False,
    }
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "json_schema_tool_ex",
                "description": "An example tool that uses a JSON schema to define the input structure.",
                "parameters": raw_params,
            },
        }
    ]

    tools = _convert_tool_spec(openai_tools, "gemini")

    assert len(tools) == 1
    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.name == "json_schema_tool_ex"
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


def test_convert_tool_spec_nested_ref_only() -> None:
    """A $ref nested deep inside an item schema (no top-level $defs) must still trigger routing."""
    raw_params = {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {"inner": {"$ref": "#/components/schemas/Thing"}},
            }
        },
    }
    tools = _convert_tool_spec(
        [{"type": "function", "function": {"name": "nested", "parameters": raw_params}}], "gemini"
    )
    decl = tools[0].function_declarations[0]  # type: ignore[index]
    assert decl.parameters is None
    assert decl.parameters_json_schema == raw_params


def test_convert_tool_spec_mixed_ref_and_plain_tools() -> None:
    """Ref-bearing and plain tools in the same call should each take the appropriate path."""
    tools = _convert_tool_spec(
        [
            {
                "type": "function",
                "function": {
                    "name": "with_ref",
                    "parameters": {
                        "$defs": {"X": {"type": "string"}},
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/X"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "plain",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            },
        ],
        "gemini",
    )
    assert len(tools) == 1
    decls = tools[0].function_declarations
    assert decls is not None
    assert len(decls) == 2
    assert decls[0].name == "with_ref"
    assert decls[0].parameters is None
    assert decls[0].parameters_json_schema is not None
    assert decls[1].name == "plain"
    assert decls[1].parameters_json_schema is None
    assert decls[1].parameters is not None
    assert decls[1].parameters.type == "OBJECT"


@pytest.mark.asyncio
async def test_gemini_with_built_in_tools() -> None:
    """Test that built-in tools are added correctly when specified."""
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Hello"}]
    google_search = types.Tool(google_search=types.GoogleSearch())
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key=api_key)
        await provider.acompletion(model=model, messages=messages, tools=[google_search])  # type: ignore[arg-type]
        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]
        assert generation_config.tools is not None
        assert len(generation_config.tools) == 1
        assert generation_config.tools[0] == google_search


@pytest.mark.asyncio
async def test_gemini_native_tool_dict_converts() -> None:
    """A gemini-native tool dict must reach the request as a typed Tool, not be dropped."""
    messages = [{"role": "user", "content": "Hello"}]
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=messages, tools=[{"google_search": {}}]),
        )
        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        generation_config = call_kwargs["config"]
        assert len(generation_config.tools) == 1
        assert generation_config.tools[0].google_search is not None


@pytest.mark.asyncio
async def test_gemini_native_tool_dict_mixes_with_function_tools() -> None:
    """Function tools and native tool dicts convert side by side."""
    messages = [{"role": "user", "content": "Hello"}]
    function_tool = {
        "type": "function",
        "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {}}},
    }
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=messages, tools=[function_tool, {"url_context": {}}]),
        )
        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        tools = call_kwargs["config"].tools
        assert len(tools) == 2
        assert any(t.url_context is not None for t in tools)
        assert any(t.function_declarations for t in tools)


@pytest.mark.parametrize("bad_tool", [{"type": "web_search"}, {"nonsense_tool": {}}])
@pytest.mark.asyncio
async def test_gemini_unknown_tool_dict_raises(bad_tool: dict[str, Any]) -> None:
    """A dict that is neither function format nor a valid native tool must raise, not vanish."""
    messages = [{"role": "user", "content": "Hello"}]
    with mock_gemini_provider():
        provider = GeminiProvider(api_key="test-api-key")
        with pytest.raises(InvalidRequestError, match=r"\[gemini\] Unsupported tool"):
            await provider._acompletion(
                CompletionParams(model_id="gemini-pro", messages=messages, tools=[bad_tool]),
            )


@pytest.mark.asyncio
async def test_streaming_completion_includes_usage_data() -> None:
    """Test that streaming chunks include usage metadata when available."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()
    mock_response.candidates[0].content.parts = [Mock()]
    mock_response.candidates[0].content.parts[0].text = "Hello"
    mock_response.candidates[0].content.parts[0].thought = None
    mock_response.candidates[0].content.parts[0].function_call = None
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=5,
        total_token_count=15,
    )

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.usage is not None, "Usage data should be included in streaming chunks"
    assert chunk.usage.prompt_tokens == 10
    assert chunk.usage.completion_tokens == 5
    assert chunk.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_streaming_completion_without_usage_metadata() -> None:
    """Test that streaming chunks handle missing usage metadata gracefully."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()
    mock_response.candidates[0].content.parts = [Mock()]
    mock_response.candidates[0].content.parts[0].text = "Hello"
    mock_response.candidates[0].content.parts[0].thought = None
    mock_response.candidates[0].content.parts[0].function_call = None
    mock_response.candidates[0].finish_reason = Mock()
    mock_response.candidates[0].finish_reason.value = None
    mock_response.model_version = "gemini-2.5-flash"

    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.usage is None, "Usage should be None when metadata is not available"
    assert chunk.choices[0].delta.content == "Hello"


def test_streaming_completion_with_tool_call() -> None:
    """Test that streaming chunks properly handle function calls."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = "get_weather"
    mock_function_call.args = {"location": "Paris"}

    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.tool_calls is not None, "Tool calls should be present in streaming chunk"
    assert len(chunk.choices[0].delta.tool_calls) == 1
    tool_call = chunk.choices[0].delta.tool_calls[0]
    assert tool_call.function is not None
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments == '{"location": "Paris"}'


def test_streaming_completion_with_tool_call_preserves_thought_signature() -> None:
    """Streaming tool call deltas should carry thought_signature in extra_content, like non-streaming."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = "get_weather"
    mock_function_call.args = {"location": "Paris"}

    original_bytes = b"test-signature-bytes"
    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None
    mock_part.thought_signature = original_bytes

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.tool_calls is not None
    tool_call = chunk.choices[0].delta.tool_calls[0]
    assert tool_call.extra_content is not None
    assert tool_call.extra_content["google"]["thought_signature"] == base64.b64encode(original_bytes).decode("utf-8")
    assert chunk.choices[0].delta.extra_content is None  # signature stays on the tool call


def test_streaming_completion_with_tool_call_no_thought_signature() -> None:
    """Streaming tool call deltas should not set extra_content when no thought_signature is present."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = "get_weather"
    mock_function_call.args = {"location": "Paris"}

    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None
    mock_part.thought_signature = None

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.tool_calls is not None
    tool_call = chunk.choices[0].delta.tool_calls[0]
    assert tool_call.extra_content is None


def test_streaming_completion_with_multiple_tool_calls() -> None:
    """Test that streaming chunks handle multiple parallel tool calls."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call_1 = Mock(id=None)
    mock_function_call_1.name = "get_weather"
    mock_function_call_1.args = {"location": "Paris"}

    mock_function_call_2 = Mock(id=None)
    mock_function_call_2.name = "get_weather"
    mock_function_call_2.args = {"location": "London"}

    mock_part_1 = Mock()
    mock_part_1.function_call = mock_function_call_1
    mock_part_1.thought = None
    mock_part_1.text = None

    mock_part_2 = Mock()
    mock_part_2.function_call = mock_function_call_2
    mock_part_2.thought = None
    mock_part_2.text = None

    mock_response.candidates[0].content.parts = [mock_part_1, mock_part_2]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.tool_calls is not None, "Tool calls should be present"
    assert len(chunk.choices[0].delta.tool_calls) == 2
    assert chunk.choices[0].delta.tool_calls[0].function is not None
    assert chunk.choices[0].delta.tool_calls[0].function.name == "get_weather"
    assert chunk.choices[0].delta.tool_calls[1].function is not None
    assert chunk.choices[0].delta.tool_calls[1].function.name == "get_weather"


def _make_single_tool_call_chunk(name: str, args: dict[str, Any]) -> Mock:
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = name
    mock_function_call.args = args

    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None
    return mock_response


def test_streaming_completion_tool_call_index_stable_across_chunks() -> None:
    """Tool call index/id must not reset to 0 for every chunk of the same stream.

    Regression test for https://github.com/mozilla-ai/any-llm/issues/1148: each
    chunk in a Gemini stream used to be converted independently, so repeated calls
    to the same function across different chunks (e.g. three separate `read_file`
    calls) all received index=0 and an identical tool call id.
    """
    tool_call_counter: list[int] = [0]

    chunk_1 = _create_openai_chunk_from_google_chunk(
        _make_single_tool_call_chunk("read_file", {"path": "src/index.ts"}), tool_call_counter
    )
    chunk_2 = _create_openai_chunk_from_google_chunk(
        _make_single_tool_call_chunk("read_file", {"path": "src/page.ts"}), tool_call_counter
    )
    chunk_3 = _create_openai_chunk_from_google_chunk(
        _make_single_tool_call_chunk("read_file", {"path": "src/router.ts"}), tool_call_counter
    )

    tool_calls = []
    for chunk in (chunk_1, chunk_2, chunk_3):
        assert chunk.choices[0].delta.tool_calls is not None
        assert len(chunk.choices[0].delta.tool_calls) == 1
        tool_calls.append(chunk.choices[0].delta.tool_calls[0])

    assert [tc.index for tc in tool_calls] == [0, 1, 2]
    assert len({tc.id for tc in tool_calls}) == 3, "Each streamed tool call must have a unique id"


def test_streaming_completion_multiple_tool_calls_within_chunk_after_prior_chunks() -> None:
    """Indices for parallel tool calls within a chunk continue from prior chunks in the stream."""
    tool_call_counter: list[int] = [0]

    first_chunk = _create_openai_chunk_from_google_chunk(
        _make_single_tool_call_chunk("read_file", {"path": "src/index.ts"}), tool_call_counter
    )
    assert first_chunk.choices[0].delta.tool_calls is not None
    assert first_chunk.choices[0].delta.tool_calls[0].index == 0

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call_1 = Mock(id=None)
    mock_function_call_1.name = "get_weather"
    mock_function_call_1.args = {"location": "Paris"}

    mock_function_call_2 = Mock(id=None)
    mock_function_call_2.name = "get_weather"
    mock_function_call_2.args = {"location": "London"}

    mock_part_1 = Mock()
    mock_part_1.function_call = mock_function_call_1
    mock_part_1.thought = None
    mock_part_1.text = None

    mock_part_2 = Mock()
    mock_part_2.function_call = mock_function_call_2
    mock_part_2.thought = None
    mock_part_2.text = None

    mock_response.candidates[0].content.parts = [mock_part_1, mock_part_2]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    second_chunk = _create_openai_chunk_from_google_chunk(mock_response, tool_call_counter)

    assert second_chunk.choices[0].delta.tool_calls is not None
    assert [tc.index for tc in second_chunk.choices[0].delta.tool_calls] == [1, 2]


async def _async_iter_chunks(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


@pytest.mark.asyncio
async def test_streaming_via_acompletion_keeps_tool_call_index_stable_across_chunks() -> None:
    """End-to-end regression test for #1148 through GoogleProvider._acompletion.

    Exercises the actual streaming plumbing (not just the pure conversion
    helper) to make sure the `tool_call_counter` created in the `_stream()`
    closure is correctly forwarded through `_convert_completion_chunk_response`'s
    `**kwargs` for every chunk of the stream, so indices/ids stay stable across
    chunks rather than resetting.
    """
    api_key = "test-api-key"
    model = "gemini-pro"
    messages = [{"role": "user", "content": "Read three files"}]

    raw_chunks = [
        _make_single_tool_call_chunk("read_file", {"path": "src/index.ts"}),
        _make_single_tool_call_chunk("read_file", {"path": "src/page.ts"}),
        _make_single_tool_call_chunk("read_file", {"path": "src/router.ts"}),
    ]

    with mock_gemini_provider() as mock_genai:
        mock_client = mock_genai.return_value
        mock_client.aio.models.generate_content_stream = AsyncMock(return_value=_async_iter_chunks(raw_chunks))

        provider = GeminiProvider(api_key=api_key)
        result = await provider._acompletion(CompletionParams(model_id=model, messages=messages, stream=True))

        tool_calls = []
        assert not isinstance(result, ChatCompletion)
        async for chunk in result:
            assert chunk.choices[0].delta.tool_calls is not None
            tool_calls.extend(chunk.choices[0].delta.tool_calls)

    assert [tc.index for tc in tool_calls] == [0, 1, 2]
    assert len({tc.id for tc in tool_calls}) == 3, "Each streamed tool call must have a unique id"


@pytest.mark.asyncio
async def test_streamed_chunks_share_one_id() -> None:
    """OpenAI clients group a stream by id, so every chunk must reuse the stream's id."""
    messages = [{"role": "user", "content": "Hello"}]
    first_stream = [
        _make_gemini_response([types.Part(text="Hello")], None),
        _make_gemini_response([types.Part(text=" there")], None),
        _make_gemini_response([types.Part(text="!")], types.FinishReason.STOP),
    ]
    second_stream = [
        _make_gemini_response([types.Part(text="Hi")], None),
        _make_gemini_response([types.Part(text="!")], types.FinishReason.STOP),
    ]

    with mock_gemini_provider() as mock_genai:
        mock_genai.return_value.aio.models.generate_content_stream = AsyncMock(
            side_effect=[_async_iter_chunks(first_stream), _async_iter_chunks(second_stream)]
        )
        provider = GeminiProvider(api_key="test-api-key")
        ids = []
        for _ in range(2):
            result = await provider._acompletion(
                CompletionParams(model_id="gemini-pro", messages=messages, stream=True)
            )
            assert not isinstance(result, ChatCompletion)
            ids.append([chunk.id async for chunk in result])

    first, second = ids
    assert len(first) == 3
    assert len(set(first)) == 1
    assert first[0].startswith("chatcmpl-")
    # Separate completions keep separate ids.
    assert second[0] != first[0]


def test_chunk_conversion_uses_the_stream_id_or_makes_its_own() -> None:
    response = _make_gemini_response([types.Part(text="Hello")], types.FinishReason.STOP)

    assert _create_openai_chunk_from_google_chunk(response, chunk_id="chatcmpl-stream").id == "chatcmpl-stream"
    assert _create_openai_chunk_from_google_chunk(response).id.startswith("chatcmpl-")


def test_convert_response_preserves_thought_signature() -> None:
    """A signed function call keeps its signature on the tool call and off the message."""
    import base64

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = "get_weather"
    mock_function_call.args = {"location": "Paris"}

    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None
    # Gemini returns thought_signature as bytes
    mock_part.thought_signature = b"test-signature-bytes"

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=15,
        total_token_count=25,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    tool_calls = response_dict["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 1
    assert "extra_content" in tool_calls[0]
    assert tool_calls[0]["extra_content"]["google"]["thought_signature"] == base64.b64encode(
        b"test-signature-bytes"
    ).decode("utf-8")
    assert response_dict["choices"][0]["message"].get("extra_content") is None  # signature stays on the tool call


def test_convert_response_no_thought_signature() -> None:
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = "get_weather"
    mock_function_call.args = {"location": "Paris"}

    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None
    mock_part.thought_signature = None

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=15,
        total_token_count=25,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    tool_calls = response_dict["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 1
    assert "extra_content" not in tool_calls[0] or tool_calls[0].get("extra_content") is None


def test_convert_response_text_part_thought_signature_rides_the_message() -> None:
    """Gemini 3 signs the final text part of a text-only answer; it lands on message.extra_content."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.usage_metadata = None

    mock_thought = Mock()
    mock_thought.thought = True
    mock_thought.text = "let me think"
    mock_thought.function_call = None
    mock_thought.thought_signature = None

    mock_text = Mock()
    mock_text.thought = None
    mock_text.text = "42"
    mock_text.function_call = None
    mock_text.thought_signature = b"test-signature-bytes"

    mock_response.candidates[0].content.parts = [mock_thought, mock_text]

    message = _convert_response_to_response_dict(mock_response)["choices"][0]["message"]

    assert message["content"] == "42"
    assert message["extra_content"] == {
        "google": {"thought_signature": base64.b64encode(b"test-signature-bytes").decode("utf-8")}
    }


def test_streaming_text_part_thought_signature_rides_the_delta() -> None:
    """The signed final part arrives with empty text on the last chunk; the delta must still carry it."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-3-flash-preview"
    mock_response.usage_metadata = None

    mock_part = Mock()
    mock_part.thought = None
    mock_part.text = ""
    mock_part.function_call = None
    mock_part.thought_signature = b"test-signature-bytes"

    mock_response.candidates[0].content.parts = [mock_part]

    delta = _create_openai_chunk_from_google_chunk(mock_response).choices[0].delta

    assert delta.content is None
    assert delta.tool_calls is None
    assert delta.extra_content == {
        "google": {"thought_signature": base64.b64encode(b"test-signature-bytes").decode("utf-8")}
    }


def test_convert_messages_text_turn_replays_thought_signature() -> None:
    """A text-only assistant turn carrying extra_content replays its signature on the text part."""
    base64_signature = base64.b64encode(b"test-signature-bytes").decode("utf-8")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "How many sheep?"},
        {"role": "assistant", "content": "42", "extra_content": {"google": {"thought_signature": base64_signature}}},
    ]

    formatted_messages, _ = _convert_messages(messages)

    assert formatted_messages[1].parts is not None
    assert formatted_messages[1].parts[0].text == "42"
    assert formatted_messages[1].parts[0].thought_signature == b"test-signature-bytes"


@pytest.mark.parametrize(
    "extra_content",
    [
        "not-a-dict",
        {"google": "not-a-dict"},
        {"anthropic": {"signature": "abc"}},
        {"google": {"thought_signature": None}},
    ],
)
def test_convert_messages_treats_a_non_google_extra_content_as_unsigned(extra_content: Any) -> None:
    """extra_content that carries no Google signature leaves the part unsigned."""
    messages: list[dict[str, Any]] = [{"role": "assistant", "content": "42", "extra_content": extra_content}]

    formatted_messages, _ = _convert_messages(messages)

    assert formatted_messages[0].parts is not None
    assert formatted_messages[0].parts[0].thought_signature is None


@pytest.mark.parametrize("signature", ["", "not!!base64@@", 123, ["sig"]])
def test_convert_messages_text_turn_rejects_an_undecodable_signature(signature: Any) -> None:
    """An undecodable signature is a caller error, not a bare pydantic ValidationError."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "42", "extra_content": {"google": {"thought_signature": signature}}}
    ]

    with pytest.raises(InvalidRequestError, match="thought_signature"):
        _convert_messages(messages)


@pytest.mark.parametrize("signature", ["", "not!!base64@@", 123, ["sig"]])
def test_convert_messages_tool_call_rejects_an_undecodable_signature(signature: Any) -> None:
    """The tool call path rejects the same shapes the text path does."""
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": signature}},
                }
            ],
        }
    ]

    with pytest.raises(InvalidRequestError, match="thought_signature"):
        _convert_messages(messages)


@pytest.mark.parametrize("signature", ["dGVzdA==", "dGVzdA", "-_8-P76_", b"test-signature-bytes"])
def test_convert_messages_accepts_every_signature_spelling_the_sdk_decodes(signature: Any) -> None:
    """Unpadded and URL-safe base64, and raw bytes, all reach the part decoded."""
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "42", "extra_content": {"google": {"thought_signature": signature}}}
    ]

    formatted_messages, _ = _convert_messages(messages)

    assert formatted_messages[0].parts is not None
    assert formatted_messages[0].parts[0].thought_signature is not None


def test_convert_messages_tool_call_without_a_signature_keeps_the_skip_sentinel() -> None:
    """An unsigned first function call still gets Google's skip sentinel, unvalidated."""
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    assert formatted_messages[0].parts is not None
    part_json = json.loads(formatted_messages[0].parts[0].model_dump_json(exclude_none=True))
    assert part_json["thought_signature"] == "skip_thought_signature_validator"


@pytest.mark.parametrize(
    ("function", "expected_args"),
    [
        ({"name": "get_weather", "arguments": '{"location": "Paris"}'}, {"location": "Paris"}),
        ({"name": "get_weather", "arguments": b'{"location": "Paris"}'}, {"location": "Paris"}),
        ({"name": "get_weather", "arguments": bytearray(b'{"location": "Paris"}')}, {"location": "Paris"}),
        ({"name": "get_weather", "arguments": {"location": "Paris"}}, {"location": "Paris"}),
        ({"name": "get_weather"}, {}),
        ({"name": "get_weather", "arguments": None}, {}),
        ({"name": "get_weather", "arguments": ""}, {}),
    ],
)
def test_convert_messages_accepts_json_or_parsed_tool_call_arguments(
    function: dict[str, Any], expected_args: dict[str, Any]
) -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": function,
                }
            ],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    assert formatted_messages[0].parts is not None
    function_call = formatted_messages[0].parts[0].function_call
    assert function_call is not None
    assert function_call.args == expected_args


@pytest.mark.parametrize(
    ("arguments", "expected_exception"),
    [
        ("{not-json", json.JSONDecodeError),
        (b"\xff", UnicodeDecodeError),
        (bytearray(b"\xff"), UnicodeDecodeError),
    ],
)
def test_convert_messages_rejects_malformed_serialized_tool_call_arguments(
    arguments: str | bytes | bytearray, expected_exception: type[Exception]
) -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": arguments},
                }
            ],
        }
    ]

    with pytest.raises(InvalidRequestError, match="must be valid JSON") as exc_info:
        _convert_messages(messages)

    assert isinstance(exc_info.value.original_exception, expected_exception)
    assert isinstance(exc_info.value.__cause__, expected_exception)


def test_convert_messages_with_thought_signature_in_extra_content() -> None:
    # Use valid base64 that round-trips correctly
    original_bytes = b"test-signature-bytes"
    base64_signature = base64.b64encode(original_bytes).decode("utf-8")

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                    "extra_content": {"google": {"thought_signature": base64_signature}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "name": "get_weather", "content": '{"temp": "20C"}'},
    ]

    formatted_messages, _ = _convert_messages(messages)

    # The assistant message with tool_calls should have the thought_signature
    # SDK decodes base64 string to bytes
    assistant_message = formatted_messages[1]
    assert assistant_message.role == "model"
    assert assistant_message.parts is not None
    assert len(assistant_message.parts) == 1
    assert assistant_message.parts[0].thought_signature == original_bytes


def _function_response_names(contents: list[types.Content]) -> list[str | None]:
    names = []
    for content in contents:
        if content.role != "user":
            continue
        for part in content.parts or []:
            if part.function_response is not None:
                names.append(part.function_response.name)
    return names


def _tool_call(call_id: str, name: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _tool_result(call_id: str, name: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": "{}"}


def _turn_shapes(contents: list[types.Content]) -> list[tuple[str, list[str]]]:
    """(role, part kinds) per turn, e.g. ("user", ["function_response", "function_response"])."""
    shapes: list[tuple[str, list[str]]] = []
    for content in contents:
        kinds = [
            "function_response" if p.function_response is not None else "function_call" if p.function_call else "text"
            for p in content.parts or []
        ]
        shapes.append((content.role or "", kinds))
    return shapes


def test_convert_messages_groups_parallel_tool_results_into_one_user_turn() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "weather and time?"},
        {"role": "assistant", "tool_calls": [_tool_call("c1", "get_weather"), _tool_call("c2", "get_time")]},
        _tool_result("c1", "get_weather"),
        _tool_result("c2", "get_time"),
    ]
    contents, _ = _convert_messages(messages, provider_name="gemini")
    assert _turn_shapes(contents) == [
        ("user", ["text"]),
        ("model", ["function_call", "function_call"]),
        ("user", ["function_response", "function_response"]),
    ]
    assert _function_response_names(contents) == ["get_weather", "get_time"]


def test_convert_messages_does_not_merge_a_tool_result_into_a_text_user_turn() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "tool_calls": [_tool_call("c1", "get_weather")]},
        {"role": "user", "content": "also, hurry up"},
        _tool_result("c1", "get_weather"),
    ]
    contents, _ = _convert_messages(messages, provider_name="gemini")
    assert _turn_shapes(contents) == [
        ("model", ["function_call"]),
        ("user", ["text"]),
        ("user", ["function_response"]),
    ]


def test_pending_function_response_parts_ignores_a_partless_user_turn() -> None:
    contents = [types.Content(role="user", parts=[])]
    assert _pending_function_response_parts(contents) is None
    assert _pending_function_response_parts([]) is None
    assert _pending_function_response_parts([types.Content(role="model", parts=[types.Part(text="x")])]) is None
    trailing = types.Content(role="user", parts=[types.Part.from_function_response(name="f", response={"ok": True})])
    # The returned list is the turn's own parts, so appending to it extends that turn in place.
    assert _pending_function_response_parts([trailing]) is trailing.parts


def test_convert_messages_accepts_a_leading_tool_result() -> None:
    contents, _ = _convert_messages([_tool_result("c1", "get_weather")], provider_name="gemini")
    assert _turn_shapes(contents) == [("user", ["function_response"])]
    assert _function_response_names(contents) == ["get_weather"]


def test_convert_messages_keeps_tool_results_of_separate_rounds_in_separate_turns() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [_tool_call("c1", "get_weather")]},
        _tool_result("c1", "get_weather"),
        {"role": "assistant", "tool_calls": [_tool_call("c2", "get_time")]},
        _tool_result("c2", "get_time"),
    ]
    contents, _ = _convert_messages(messages, provider_name="gemini")
    assert _turn_shapes(contents) == [
        ("user", ["text"]),
        ("model", ["function_call"]),
        ("user", ["function_response"]),
        ("model", ["function_call"]),
        ("user", ["function_response"]),
    ]
    assert _function_response_names(contents) == ["get_weather", "get_time"]


def test_convert_messages_resolves_tool_result_name_from_tool_call_id() -> None:
    """OpenAI tool messages carry no name: resolve it from the assistant's tool_calls by id, in any order."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Temperature and population of Toronto?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_temperature", "arguments": "{}"}},
                {"id": "call_2", "type": "function", "function": {"name": "get_population", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": '{"value": 2794356}'},
        {"role": "tool", "tool_call_id": "call_1", "content": "8 degrees"},
    ]

    formatted_messages, _ = _convert_messages(messages)

    assert _function_response_names(formatted_messages) == ["get_temperature", "get_population"]


def test_convert_messages_tool_result_name_explicit_wins_else_unknown() -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
                {"type": "function", "function": {"name": "no_id", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "explicit_name", "content": "{}"},
        {"role": "tool", "tool_call_id": "call_9", "content": "{}"},  # an id no tool_call carries
        {"role": "tool", "content": "{}"},  # neither side carries an id: nothing to resolve
    ]

    formatted_messages, _ = _convert_messages(messages)

    assert _function_response_names(formatted_messages) == ["explicit_name", "unknown", "unknown"]


def test_convert_messages_replayed_message_object_keeps_thought_signature() -> None:
    """Replaying a returned ChatCompletionMessage (dumped as acompletion does) must keep the signature."""
    base64_signature = base64.b64encode(b"test-signature-bytes").decode("utf-8")
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="call_123",
                type="function",
                function=Function(name="get_weather", arguments='{"location": "Paris"}'),
                extra_content={"google": {"thought_signature": base64_signature}},
            )
        ],
    )
    replayed = message.model_dump(exclude_none=True, exclude={"reasoning"})

    formatted_messages, _ = _convert_messages([{"role": "user", "content": "What is the weather?"}, replayed])

    assert replayed["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": base64_signature}}
    assert formatted_messages[1].parts is not None
    assert formatted_messages[1].parts[0].thought_signature == b"test-signature-bytes"


def test_convert_messages_with_base64_image() -> None:
    image_b64 = base64.b64encode(TEST_IMAGE_BYTES).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    image_part = parts[0]
    assert image_part.inline_data is not None
    assert image_part.inline_data.mime_type == "image/jpeg"
    assert image_part.inline_data.data == TEST_IMAGE_BYTES


def test_convert_messages_with_url_image() -> None:
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    image_part = parts[0]
    assert image_part.file_data is not None
    assert image_part.file_data.file_uri == "https://example.com/a.png"
    assert image_part.file_data.mime_type == "image/png"


def test_convert_messages_with_input_audio() -> None:
    audio_b64 = base64.b64encode(TEST_AUDIO_BYTES).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    audio_part = parts[0]
    assert audio_part.inline_data is not None
    assert audio_part.inline_data.mime_type == "audio/wav"
    assert audio_part.inline_data.data == TEST_AUDIO_BYTES


@pytest.mark.parametrize("input_audio", [{"data": "AAAA"}, {"data": "AAAA", "format": 1}, "AAAA", None])
def test_convert_messages_malformed_input_audio_raises_invalid_request(input_audio: object) -> None:
    messages = [{"role": "user", "content": [{"type": "input_audio", "input_audio": input_audio}]}]

    with pytest.raises(InvalidRequestError, match=r"input_audio\.data and input_audio\.format are required"):
        _convert_messages(messages)


def test_convert_messages_non_ascii_base64_raises_invalid_request() -> None:
    messages = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "é", "format": "wav"}}]}]

    with pytest.raises(InvalidRequestError, match="invalid base64"):
        _convert_messages(messages)


def test_convert_messages_with_base64_pdf() -> None:
    pdf_b64 = base64.b64encode(TEST_PDF_BYTES).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {"filename": "document.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"},
                }
            ],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    file_part = parts[0]
    assert file_part.inline_data is not None
    assert file_part.inline_data.mime_type == "application/pdf"
    assert file_part.inline_data.data == TEST_PDF_BYTES


def test_convert_messages_mixed_text_and_media() -> None:
    image_b64 = base64.b64encode(TEST_IMAGE_BYTES).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": f"data:application/pdf;base64,{base64.b64encode(TEST_PDF_BYTES).decode('utf-8')}",
                    },
                },
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            ],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 4
    assert parts[0].text == "Compare these"
    assert parts[1].file_data is not None
    assert parts[2].inline_data is not None
    assert parts[2].inline_data.mime_type == "application/pdf"
    assert parts[3].inline_data is not None
    assert parts[3].inline_data.mime_type == "image/jpeg"


def test_convert_messages_image_at_inline_limit_is_accepted() -> None:
    limit_bytes = b"a" * (20 * 1024 * 1024)
    limit_b64 = base64.b64encode(limit_bytes).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{limit_b64}"}}],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.data == limit_bytes


def test_convert_messages_oversized_image_raises_invalid_request() -> None:
    oversized_bytes = b"a" * (20 * 1024 * 1024 + 1)
    oversized_b64 = base64.b64encode(oversized_bytes).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{oversized_b64}"}}],
        }
    ]

    with pytest.raises(InvalidRequestError, match="20 MB inline upload limit"):
        _convert_messages(messages)


def test_convert_messages_invalid_base64_raises_invalid_request() -> None:
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not-valid-***"}}],
        }
    ]

    with pytest.raises(InvalidRequestError, match="invalid base64"):
        _convert_messages(messages)


def test_convert_messages_replays_assistant_text_ahead_of_its_tool_calls() -> None:
    """A turn that spoke and then called a tool replays as [text, function_call], signatures on their own parts."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Tell me your plan, then get the weather."},
        {
            "role": "assistant",
            "content": "I will look up the weather in Paris.",
            "extra_content": {"google": {"thought_signature": "dGV4dA=="}},
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                    "extra_content": {"google": {"thought_signature": "Y2FsbA=="}},
                }
            ],
        },
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[1].parts
    assert parts is not None
    assert [part.text for part in parts] == ["I will look up the weather in Paris.", None]
    assert parts[0].function_call is None
    assert parts[0].thought_signature == b"text"
    assert parts[1].function_call is not None
    assert parts[1].function_call.name == "get_weather"
    assert parts[1].thought_signature == b"call"


def test_convert_messages_assistant_text_parts_become_one_text_part() -> None:
    """Assistant content given as OpenAI text parts is sent as text, like a string."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello, "}, {"type": "text", "text": "how can I help?"}],
        },
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[1].parts
    assert parts is not None
    assert [part.text for part in parts] == ["Hello, how can I help?"]


def test_convert_messages_assistant_refusal_part_is_kept_in_order() -> None:
    """A refusal part is the model's own words, so it is replayed in place, not dropped."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Part one. "},
                {"type": "refusal", "refusal": "I can't help with that."},
            ],
        },
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[1].parts
    assert parts is not None
    assert [part.text for part in parts] == ["Part one. I can't help with that."]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "refusal", "refusal": "No."}], "No."),
        ([{"type": "refusal"}, {"type": "text", "text": "Hi"}], "Hi"),
        ([{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Hi"}], "Hi"),
        ([], ""),
    ],
)
def test_convert_messages_assistant_content_parts_skip_what_has_no_text(content: Any, expected: str) -> None:
    """A refusal alone is replayed, and parts without text (or of other types) add nothing."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": content},
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[1].parts
    assert parts is not None
    assert [part.text for part in parts] == [expected]


@pytest.mark.parametrize("content", [None, "", [{"type": "text", "text": "ignored"}]])
def test_convert_messages_tool_call_turn_without_text_emits_only_function_calls(content: Any) -> None:
    """Only a non-empty string adds a text part to a tool-call turn; the first call keeps the skip sentinel."""
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ],
        },
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    assert len(parts) == 1
    assert parts[0].function_call is not None
    assert parts[0].thought_signature is not None


def test_convert_messages_tool_call_turn_rejects_an_undecodable_text_signature() -> None:
    """The text part of a tool-call turn goes through the same signature check as a text-only turn."""
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "I will look up the weather.",
            "extra_content": {"google": {"thought_signature": 12345}},
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ],
        },
    ]

    with pytest.raises(InvalidRequestError, match="thought_signature"):
        _convert_messages(messages)


def test_convert_messages_round_trips_a_text_and_tool_call_turn() -> None:
    """Response -> ChatCompletionMessage -> dump (as acompletion replays it) -> model turn keeps text and both signatures."""
    response = _make_gemini_response(
        [
            types.Part(text="I will look up the weather in Paris.", thought_signature=b"text-sig"),
            types.Part(
                function_call=types.FunctionCall(name="get_weather", args={"location": "Paris"}),
                thought_signature=b"call-sig",
            ),
        ],
        types.FinishReason.STOP,
    )
    message = ChatCompletionMessage.model_validate(
        _convert_response_to_response_dict(response)["choices"][0]["message"]
    )
    replayed = message.model_dump(exclude_none=True, exclude={"reasoning"})

    formatted_messages, _ = _convert_messages([{"role": "user", "content": "Plan, then weather?"}, replayed])

    parts = formatted_messages[1].parts
    assert parts is not None
    assert [part.text for part in parts] == ["I will look up the weather in Paris.", None]
    assert parts[0].thought_signature == b"text-sig"
    assert parts[1].function_call is not None
    assert parts[1].thought_signature == b"call-sig"


def test_convert_messages_without_thought_signature_uses_skip_sentinel() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "name": "get_weather", "content": '{"temp": "20C"}'},
    ]

    formatted_messages, _ = _convert_messages(messages)

    # The assistant message should use skip sentinel for first tool call
    # SDK may decode the sentinel string, so just verify it's set (not None)
    assistant_message = formatted_messages[1]
    assert assistant_message.role == "model"
    assert assistant_message.parts is not None
    assert len(assistant_message.parts) == 1
    assert assistant_message.parts[0].thought_signature is not None


def test_convert_messages_parallel_tool_calls_only_first_gets_skip_sentinel() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Get weather for Paris and London"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "London"}'},
                },
            ],
        },
    ]

    formatted_messages, _ = _convert_messages(messages)

    assistant_message = formatted_messages[1]
    assert assistant_message.parts is not None
    assert len(assistant_message.parts) == 2
    # First tool call should have skip sentinel set (SDK decodes to bytes)
    assert assistant_message.parts[0].thought_signature is not None
    # Second tool call should have None (no sentinel)
    assert assistant_message.parts[1].thought_signature is None


@pytest.mark.parametrize(
    ("tool_content", "expected_response"),
    [
        ('{"temp": "20C"}', {"temp": "20C"}),
        (b'{"temp": "20C"}', {"temp": "20C"}),
        (bytearray(b'{"temp": "20C"}'), {"temp": "20C"}),
        (b"\xff", {"result": b"\xff"}),
        (bytearray(b"\xff"), {"result": bytearray(b"\xff")}),
        ({"temp": "20C"}, {"temp": "20C"}),
        ("[]", {"result": []}),
        ([], {"result": []}),
        ([{"type": "text", "text": "ok"}], {"result": [{"type": "text", "text": "ok"}]}),
        ("1", {"result": 1}),
        ("not JSON", {"result": "not JSON"}),
    ],
)
def test_convert_messages_tool_response_accepts_json_or_parsed_content(
    tool_content: Any, expected_response: dict[str, Any]
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "name": "get_weather", "content": tool_content},
    ]

    formatted_messages, _ = _convert_messages(messages)

    tool_message = formatted_messages[2]
    assert tool_message.role == "user"
    assert tool_message.parts is not None
    assert len(tool_message.parts) == 1
    function_response = tool_message.parts[0].function_response
    assert function_response is not None
    assert function_response.response == expected_response
    assert function_response.parts is None


MULTIMODAL_TOOL_MODEL = "gemini-3.5-flash"


def _image_block(mime_type: str, data: bytes) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64.b64encode(data).decode()}"}}


def _tool_function_response(content: Any, model: str | None = MULTIMODAL_TOOL_MODEL) -> types.FunctionResponse:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "tool_calls": [_tool_call("c1", "take_screenshot")]},
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    contents, _ = _convert_messages(messages, model=model)
    assert contents[1].parts is not None
    function_response = contents[1].parts[0].function_response
    assert function_response is not None
    return function_response


def _media(function_response: types.FunctionResponse) -> list[tuple[str | None, str | None, bytes | None]]:
    assert function_response.parts is not None
    blobs = [part.inline_data for part in function_response.parts]
    return [(blob.display_name, blob.mime_type, blob.data) for blob in blobs if blob is not None]


def test_convert_messages_tool_result_media_becomes_unnamed_function_response_parts_in_order() -> None:
    pdf = {"type": "file", "file": {"file_data": f"data:application/pdf;base64,{base64.b64encode(b'%PDF').decode()}"}}
    content = [
        {"type": "text", "text": "Login page:"},
        _image_block("image/png", TEST_IMAGE_BYTES),
        {"type": "text", "text": "Home page:"},
        _image_block("image/jpeg", b"second-image"),
        pdf,
    ]

    function_response = _tool_function_response(content)

    assert function_response.response == {
        "result": [{"type": "text", "text": "Login page:"}, {"type": "text", "text": "Home page:"}]
    }
    assert _media(function_response) == [
        (None, "image/png", TEST_IMAGE_BYTES),
        (None, "image/jpeg", b"second-image"),
        (None, "application/pdf", b"%PDF"),
    ]


def test_convert_messages_tool_result_media_in_json_string_content_is_extracted() -> None:
    function_response = _tool_function_response(json.dumps([_image_block("image/png", TEST_IMAGE_BYTES)]))

    assert function_response.response == {"result": []}
    assert _media(function_response) == [(None, "image/png", TEST_IMAGE_BYTES)]


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        {"type": "image_url", "image_url": "data:image/png;base64,iVBORw=="},
        {"type": "image_url", "image_url": None},
        {"type": "image_url", "image_url": {}},
        {"type": "image_url", "image_url": {"url": "data:image/gif;base64,R0lGOD=="}},
        {"type": "file", "file": {"file_id": "files/abc"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        "plain string",
    ],
)
def test_convert_messages_tool_result_keeps_media_the_api_cannot_read_in_the_response(block: Any) -> None:
    function_response = _tool_function_response([block])

    assert function_response.response == {"result": [block]}
    assert function_response.parts is None


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-flash-latest", None])
def test_convert_messages_tool_result_media_stays_in_the_response_for_older_models(model: str | None) -> None:
    content = [{"type": "text", "text": "Screenshot:"}, _image_block("image/png", TEST_IMAGE_BYTES)]

    function_response = _tool_function_response(content, model=model)

    assert function_response.response == {"result": content}
    assert function_response.parts is None


@pytest.mark.parametrize(
    ("url", "match"),
    [
        ("data:image/png;base64,not base64!", "contains invalid base64 data"),
        ("data:image/png,raw", "must be a base64-encoded data URI"),
    ],
)
def test_convert_messages_tool_result_rejects_an_unusable_data_uri(url: str, match: str) -> None:
    with pytest.raises(InvalidRequestError, match=match):
        _tool_function_response([{"type": "image_url", "image_url": {"url": url}}])


def test_convert_messages_tool_result_rejects_an_image_over_the_inline_limit() -> None:
    url = f"data:image/png;base64,{'A' * (28 * 1024 * 1024)}"

    with pytest.raises(InvalidRequestError, match="exceeds the 20 MB inline upload limit"):
        _tool_function_response([{"type": "image_url", "image_url": {"url": url}}])


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gemini-3-flash-preview", True),
        ("gemini-3.5-flash", True),
        ("models/gemini-3.5-flash", True),
        ("publishers/google/models/gemini-3.1-pro-preview", True),
        ("gemini-10.0-pro", True),
        ("gemini-2.5-flash", False),
        ("gemini-1.5-pro", False),
        ("gemini-flash-latest", False),
        ("gemma-3-27b-it", False),
        ("tunedModels/my-gemini-3-model", False),
        (None, False),
    ],
)
def test_supports_multimodal_function_responses(model: str | None, expected: bool) -> None:
    assert _supports_multimodal_function_responses(model) is expected


def test_convert_completion_params_sends_tool_result_images_as_parts_for_the_model() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "assistant", "tool_calls": [_tool_call("c1", "take_screenshot")]},
        {"role": "tool", "tool_call_id": "c1", "content": [_image_block("image/png", TEST_IMAGE_BYTES)]},
    ]

    result = GoogleProvider._convert_completion_params(
        CompletionParams(model_id=MULTIMODAL_TOOL_MODEL, messages=messages), provider_name="gemini"
    )

    function_response = result["contents"][1].parts[0].function_response
    assert _media(function_response) == [(None, "image/png", TEST_IMAGE_BYTES)]


def test_streaming_completion_with_tool_call_without_args() -> None:
    """Test streaming chunks handle function calls with args=None."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_function_call = Mock(id=None)
    mock_function_call.name = "no_args_function"
    mock_function_call.args = None

    mock_part = Mock()
    mock_part.function_call = mock_function_call
    mock_part.thought = None
    mock_part.text = None

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = None
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.tool_calls is not None
    assert len(chunk.choices[0].delta.tool_calls) == 1
    tool_call = chunk.choices[0].delta.tool_calls[0]
    assert tool_call.function is not None
    assert tool_call.function.name == "no_args_function"
    assert tool_call.function.arguments == "{}"
    assert chunk.choices[0].finish_reason is None


def test_streaming_completion_with_finish_reason_none() -> None:
    """Test streaming chunks handle finish_reason=None properly."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()
    mock_response.candidates[0].content.parts = [Mock()]
    mock_response.candidates[0].content.parts[0].text = "Hello"
    mock_response.candidates[0].content.parts[0].thought = None
    mock_response.candidates[0].content.parts[0].function_call = None
    mock_response.candidates[0].finish_reason = None
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.content == "Hello"
    assert chunk.choices[0].finish_reason is None


def test_streaming_completion_with_reasoning_content() -> None:
    """Test streaming chunks handle reasoning/thought content."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_thought_part = Mock()
    mock_thought_part.thought = True
    mock_thought_part.text = "Let me think about this..."
    mock_thought_part.function_call = None

    mock_text_part = Mock()
    mock_text_part.thought = None
    mock_text_part.text = "The answer is 42."
    mock_text_part.function_call = None

    mock_response.candidates[0].content.parts = [mock_thought_part, mock_text_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.content == "The answer is 42."
    assert chunk.choices[0].delta.reasoning is not None
    assert chunk.choices[0].delta.reasoning.content == "Let me think about this..."
    assert chunk.choices[0].finish_reason == "stop"


def test_streaming_completion_with_function_call_none() -> None:
    """Test streaming chunks handle parts where function_call is None (falsy path)."""
    from any_llm.providers.gemini.utils import _create_openai_chunk_from_google_chunk

    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Just text content"

    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"
    mock_response.usage_metadata = None

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.choices[0].delta.content == "Just text content"
    assert chunk.choices[0].delta.tool_calls is None
    assert chunk.choices[0].finish_reason == "stop"


def test_convert_response_extracts_cached_tokens() -> None:
    """Test that cached_content_token_count is extracted into prompt_tokens_details."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Hello!"
    mock_response.candidates[0].content.parts = [mock_part]

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
        cached_content_token_count=80,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    assert response_dict["usage"]["prompt_tokens"] == 100
    assert response_dict["usage"]["completion_tokens"] == 50
    assert response_dict["usage"]["total_tokens"] == 150
    assert response_dict["usage"]["prompt_tokens_details"].cached_tokens == 80


def _audio_cache_hit_usage() -> types.GenerateContentResponseUsageMetadata:
    """A prompt of 100 text and 300 audio tokens, 250 of them read from the cache: 50 text and 200 audio."""
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=400,
        candidates_token_count=10,
        total_token_count=410,
        cached_content_token_count=250,
        prompt_tokens_details=[
            types.ModalityTokenCount(modality=types.MediaModality.TEXT, token_count=100),
            types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=300),
        ],
        cache_tokens_details=[
            types.ModalityTokenCount(modality=types.MediaModality.TEXT, token_count=50),
            types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=200),
        ],
    )


def test_convert_response_extracts_cached_audio_tokens() -> None:
    response = _make_gemini_response([types.Part(text="Hello!")], types.FinishReason.STOP)
    response.usage_metadata = _audio_cache_hit_usage()

    details = _convert_response_to_response_dict(response)["usage"]["prompt_tokens_details"]

    assert (details.cached_tokens, details.audio_tokens, details.cached_audio_tokens) == (250, 300, 200)


def test_streaming_chunk_extracts_cached_audio_tokens() -> None:
    response = _make_gemini_response([types.Part(text="Hello!")], types.FinishReason.STOP)
    response.model_version = "gemini-2.5-flash"
    response.usage_metadata = _audio_cache_hit_usage()

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.usage is not None
    assert chunk.usage.prompt_tokens_details is not None
    assert chunk.usage.prompt_tokens_details.cached_audio_tokens == 200


def test_convert_response_includes_tool_use_prompt_tokens() -> None:
    response = _make_gemini_response([types.Part(text="Hello!")], types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        cached_content_token_count=80,
        candidates_token_count=20,
        thoughts_token_count=None,
        tool_use_prompt_token_count=10,
        total_token_count=130,
    )

    response_dict = _convert_response_to_response_dict(response)

    assert response_dict["usage"]["prompt_tokens"] == 110
    assert response_dict["usage"]["completion_tokens"] == 20
    assert response_dict["usage"]["total_tokens"] == 130
    assert response_dict["usage"]["prompt_tokens_details"].cached_tokens == 80


def test_convert_response_without_cached_tokens() -> None:
    """Test that prompt_tokens_details is absent when no cached tokens are present."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Hello!"
    mock_response.candidates[0].content.parts = [mock_part]

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    assert response_dict["usage"]["prompt_tokens"] == 100
    assert "prompt_tokens_details" not in response_dict["usage"]


def test_streaming_chunk_extracts_cached_tokens() -> None:
    """Test that streaming chunks extract cached_content_token_count into prompt_tokens_details."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Hello!"
    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
        cached_content_token_count=80,
    )

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.usage is not None
    assert chunk.usage.prompt_tokens == 100
    assert chunk.usage.completion_tokens == 50
    assert chunk.usage.prompt_tokens_details is not None
    assert chunk.usage.prompt_tokens_details.cached_tokens == 80


def test_streaming_chunk_includes_tool_use_prompt_tokens() -> None:
    response = _make_gemini_response([types.Part(text="Hello!")], types.FinishReason.STOP)
    response.model_version = "gemini-2.5-flash"
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        cached_content_token_count=80,
        candidates_token_count=20,
        thoughts_token_count=None,
        tool_use_prompt_token_count=10,
        total_token_count=130,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.usage is not None
    assert chunk.usage.prompt_tokens == 110
    assert chunk.usage.completion_tokens == 20
    assert chunk.usage.total_tokens == 130
    assert chunk.usage.prompt_tokens_details is not None
    assert chunk.usage.prompt_tokens_details.cached_tokens == 80


def test_streaming_chunk_without_cached_tokens() -> None:
    """Test that streaming chunks have no prompt_tokens_details when no cache is used."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Hello!"
    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
    )

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.usage is not None
    assert chunk.usage.prompt_tokens == 100
    assert chunk.usage.prompt_tokens_details is None


def test_convert_response_includes_thought_tokens() -> None:
    """Test that thought tokens are folded into completion_tokens and surfaced as reasoning_tokens."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "36"
    mock_response.candidates[0].content.parts = [mock_part]

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=20,
        candidates_token_count=198,
        thoughts_token_count=405,
        total_token_count=623,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    usage = response_dict["usage"]
    assert usage["completion_tokens"] == 603
    assert usage["completion_tokens_details"].reasoning_tokens == 405
    assert usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]


def test_streaming_chunk_includes_thought_tokens() -> None:
    """Test that streaming usage folds thought tokens into completion_tokens with reasoning_tokens detail."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "36"
    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=20,
        candidates_token_count=198,
        thoughts_token_count=405,
        total_token_count=623,
    )

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.usage is not None
    assert chunk.usage.completion_tokens == 603
    assert chunk.usage.completion_tokens_details is not None
    assert chunk.usage.completion_tokens_details.reasoning_tokens == 405
    assert chunk.usage.prompt_tokens + chunk.usage.completion_tokens == chunk.usage.total_tokens


def test_convert_response_breaks_out_image_output_tokens() -> None:
    response = _make_gemini_response([types.Part(text="Here is your apple.")], types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=11,
        candidates_token_count=1300,
        candidates_tokens_details=[
            types.ModalityTokenCount(modality=types.MediaModality.TEXT, token_count=10),
            types.ModalityTokenCount(modality=types.MediaModality.IMAGE, token_count=1290),
        ],
        total_token_count=1311,
    )

    usage = _convert_response_to_response_dict(response)["usage"]

    assert usage["completion_tokens"] == 1300
    assert usage["total_tokens"] == 1311
    assert usage["completion_tokens_details"] == CompletionTokensDetails(image_tokens=1290)


def test_streaming_chunk_breaks_out_audio_output_tokens() -> None:
    response = _make_gemini_response(None, types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=9,
        candidates_token_count=85,
        candidates_tokens_details=[types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=85)],
        total_token_count=94,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.usage is not None
    assert chunk.usage.completion_tokens == 85
    assert chunk.usage.completion_tokens_details == CompletionTokensDetails(audio_tokens=85)


def test_convert_response_combines_thought_and_summed_image_tokens() -> None:
    response = _make_gemini_response([types.Part(text="Two apples.")], types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=11,
        candidates_token_count=2590,
        thoughts_token_count=200,
        candidates_tokens_details=[
            types.ModalityTokenCount(modality=types.MediaModality.IMAGE, token_count=1290),
            types.ModalityTokenCount(modality=types.MediaModality.TEXT, token_count=10),
            types.ModalityTokenCount(modality=types.MediaModality.IMAGE, token_count=1290),
            types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=None),
        ],
        total_token_count=2801,
    )

    usage = _convert_response_to_response_dict(response)["usage"]

    assert usage["completion_tokens"] == 2790
    assert usage["completion_tokens_details"] == CompletionTokensDetails(reasoning_tokens=200, image_tokens=2580)


def test_streaming_chunk_breaks_out_image_output_tokens() -> None:
    response = _make_gemini_response(None, types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=11,
        candidates_token_count=1290,
        candidates_tokens_details=[types.ModalityTokenCount(modality=types.MediaModality.IMAGE, token_count=1290)],
        total_token_count=1301,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.usage is not None
    assert chunk.usage.completion_tokens_details == CompletionTokensDetails(image_tokens=1290)


def test_convert_response_breaks_out_audio_input_tokens() -> None:
    response = _make_gemini_response([types.Part(text="A dog barks.")], types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=3020,
        prompt_tokens_details=[
            types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=3000),
            types.ModalityTokenCount(modality=types.MediaModality.TEXT, token_count=20),
        ],
        tool_use_prompt_token_count=50,
        tool_use_prompt_tokens_details=[types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=50)],
        candidates_token_count=4,
        total_token_count=3074,
    )

    usage = _convert_response_to_response_dict(response)["usage"]

    assert usage["prompt_tokens"] == 3070
    assert usage["prompt_tokens_details"] == PromptTokensDetails(audio_tokens=3050)
    assert "completion_tokens_details" not in usage


def test_convert_response_combines_cached_and_audio_input_tokens() -> None:
    response = _make_gemini_response([types.Part(text="A dog barks.")], types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=3020,
        cached_content_token_count=3000,
        prompt_tokens_details=[types.ModalityTokenCount(modality=types.MediaModality.AUDIO, token_count=3000)],
        candidates_token_count=4,
        total_token_count=3024,
    )

    usage = _convert_response_to_response_dict(response)["usage"]

    assert usage["prompt_tokens_details"] == PromptTokensDetails(cached_tokens=3000, audio_tokens=3000)


def _grounded_response(web_search_queries: list[str] | None) -> types.GenerateContentResponse:
    response = _make_gemini_response([types.Part(text="It is sunny.")], types.FinishReason.STOP)
    assert response.candidates is not None
    response.candidates[0].grounding_metadata = types.GroundingMetadata(web_search_queries=web_search_queries)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=20, candidates_token_count=5, total_token_count=25
    )
    return response


def test_convert_response_reports_grounding_queries_as_web_search_requests() -> None:
    response = _grounded_response(["weather paris", "weather paris tomorrow"])

    completion = GeminiProvider._convert_completion_response(
        (_convert_response_to_response_dict(response), "gemini-3-flash")
    )

    assert completion.usage is not None
    assert completion.usage.server_tool_use == ServerToolUsage(web_search_requests=2)
    assert completion.usage.model_dump()["server_tool_use"] == {"web_search_requests": 2}


def test_streaming_chunk_reports_grounding_queries_as_web_search_requests() -> None:
    chunk = _create_openai_chunk_from_google_chunk(_grounded_response(["weather paris"]))

    assert chunk.usage is not None
    assert chunk.usage.server_tool_use == ServerToolUsage(web_search_requests=1)


def test_convert_response_sums_grounding_queries_across_candidates() -> None:
    response = _grounded_response(["a"])
    assert response.candidates is not None
    response.candidates.append(
        types.Candidate(index=1, grounding_metadata=types.GroundingMetadata(web_search_queries=["b", "c"]))
    )

    usage = _convert_response_to_response_dict(response)["usage"]

    assert usage["server_tool_use"] == ServerToolUsage(web_search_requests=3)


@pytest.mark.parametrize("web_search_queries", [None, []], ids=["no-queries", "empty-queries"])
def test_convert_response_omits_server_tool_use_without_grounding_queries(
    web_search_queries: list[str] | None,
) -> None:
    usage = _convert_response_to_response_dict(_grounded_response(web_search_queries))["usage"]

    assert "server_tool_use" not in usage


def test_convert_response_without_grounding_keeps_the_openai_usage_shape() -> None:
    response = _make_gemini_response([types.Part(text="Hi.")], types.FinishReason.STOP)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=3, candidates_token_count=1, total_token_count=4
    )

    completion = GeminiProvider._convert_completion_response(
        (_convert_response_to_response_dict(response), "gemini-3-flash")
    )

    assert completion.usage is not None
    assert completion.usage.server_tool_use is None
    assert "server_tool_use" not in completion.usage.model_dump()


def test_convert_response_without_thought_tokens() -> None:
    """Test that completion_tokens_details stays absent when the model produced no thoughts."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Hello!"
    mock_response.candidates[0].content.parts = [mock_part]

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
    )

    response_dict = _convert_response_to_response_dict(mock_response)

    assert response_dict["usage"]["completion_tokens"] == 50
    assert "completion_tokens_details" not in response_dict["usage"]


def test_streaming_chunk_without_thought_tokens() -> None:
    """Test that streaming usage has no completion_tokens_details when the model produced no thoughts."""
    mock_response = Mock()
    mock_response.candidates = [Mock()]
    mock_response.candidates[0].content = Mock()

    mock_part = Mock()
    mock_part.thought = None
    mock_part.function_call = None
    mock_part.text = "Hello!"
    mock_response.candidates[0].content.parts = [mock_part]
    mock_response.candidates[0].finish_reason = types.FinishReason.STOP
    mock_response.model_version = "gemini-2.5-flash"

    mock_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
    )

    chunk = _create_openai_chunk_from_google_chunk(mock_response)

    assert chunk.usage is not None
    assert chunk.usage.completion_tokens == 50
    assert chunk.usage.completion_tokens_details is None


def test_convert_completion_response_preserves_prompt_tokens_details() -> None:
    """Test that _convert_completion_response passes prompt_tokens_details through to ChatCompletion."""
    response_dict = {
        "id": "google_genai_response",
        "model": "google/genai",
        "created": 0,
        "choices": [
            {
                "message": {"role": "assistant", "content": "Hello!", "tool_calls": None},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": PromptTokensDetails(cached_tokens=80),
        },
    }

    result = GoogleProvider._convert_completion_response((response_dict, "test-model"))

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 80


def test_convert_completion_response_preserves_message_extra_content() -> None:
    """The text-part signature placed on the message dict reaches the public ChatCompletion."""
    extra_content = {"google": {"thought_signature": "dGVzdA=="}}
    response_dict = {
        "id": "google_genai_response",
        "model": "google/genai",
        "created": 0,
        "choices": [
            {
                "message": {"role": "assistant", "content": "42", "tool_calls": None, "extra_content": extra_content},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    result = GoogleProvider._convert_completion_response((response_dict, "test-model"))

    assert result.choices[0].message.extra_content == extra_content


def test_convert_completion_response_preserves_completion_tokens_details() -> None:
    """Test that _convert_completion_response passes completion_tokens_details through to ChatCompletion."""
    response_dict = {
        "id": "google_genai_response",
        "model": "google/genai",
        "created": 0,
        "choices": [
            {
                "message": {"role": "assistant", "content": "Hello!", "tool_calls": None},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 603,
            "total_tokens": 623,
            "completion_tokens_details": CompletionTokensDetails(reasoning_tokens=405),
        },
    }

    result = GoogleProvider._convert_completion_response((response_dict, "test-model"))

    assert result.usage is not None
    assert result.usage.completion_tokens == 603
    assert result.usage.completion_tokens_details is not None
    assert result.usage.completion_tokens_details.reasoning_tokens == 405


def test_merge_timeout_creates_http_options_when_absent() -> None:
    """Test that _merge_timeout_into_http_options creates HttpOptions when none exists."""
    kwargs: dict[str, Any] = {}
    GoogleProvider._merge_timeout_into_http_options(30.0, kwargs)
    assert isinstance(kwargs["http_options"], types.HttpOptions)
    assert kwargs["http_options"].timeout == 30_000


def test_merge_timeout_sets_dict_http_options_when_missing() -> None:
    """Test that _merge_timeout_into_http_options fills timeout on a dict without one."""
    kwargs: dict[str, Any] = {"http_options": {"base_url": "https://example.com"}}
    GoogleProvider._merge_timeout_into_http_options(15.0, kwargs)
    assert kwargs["http_options"]["timeout"] == 15_000
    assert kwargs["http_options"]["base_url"] == "https://example.com"


def test_merge_timeout_does_not_override_dict_http_options() -> None:
    """Test that _merge_timeout_into_http_options preserves existing dict timeout."""
    kwargs: dict[str, Any] = {"http_options": {"timeout": 5_000}}
    GoogleProvider._merge_timeout_into_http_options(60.0, kwargs)
    assert kwargs["http_options"]["timeout"] == 5_000


def test_merge_timeout_sets_http_options_object_when_missing() -> None:
    """Test that _merge_timeout_into_http_options fills timeout on HttpOptions without one."""
    kwargs: dict[str, Any] = {"http_options": types.HttpOptions(base_url="https://example.com")}
    GoogleProvider._merge_timeout_into_http_options(20.0, kwargs)
    assert kwargs["http_options"].timeout == 20_000
    assert kwargs["http_options"].base_url == "https://example.com"


def test_merge_timeout_does_not_override_http_options_object() -> None:
    """Test that _merge_timeout_into_http_options preserves existing HttpOptions timeout."""
    kwargs: dict[str, Any] = {"http_options": types.HttpOptions(timeout=5_000)}
    GoogleProvider._merge_timeout_into_http_options(60.0, kwargs)
    assert kwargs["http_options"].timeout == 5_000


@pytest.mark.asyncio
async def test_timeout_kwarg_through_public_api() -> None:
    """Test the exact reproduction case from issue #901: timeout via any_llm.acompletion."""
    import any_llm

    with mock_gemini_provider() as mock_genai:
        await any_llm.acompletion(
            model="gemini-pro",
            provider="gemini",
            messages=[{"role": "user", "content": "hello"}],
            api_key="test-key",
            timeout=120.0,
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        config = call_kwargs["config"]
        assert config.http_options is not None
        assert config.http_options.timeout == 120_000


@pytest.mark.asyncio
async def test_timeout_kwarg_routed_to_http_options() -> None:
    """Test that timeout kwarg is converted to HttpOptions on GenerateContentConfig."""
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=[{"role": "user", "content": "Hello"}]),
            timeout=120.0,
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        config = call_kwargs["config"]
        assert config.http_options is not None
        assert config.http_options.timeout == 120_000


@pytest.mark.asyncio
async def test_timeout_kwarg_does_not_override_explicit_http_options_timeout() -> None:
    """Test that explicit http_options timeout takes precedence over timeout kwarg."""
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=[{"role": "user", "content": "Hello"}]),
            timeout=120.0,
            http_options=types.HttpOptions(timeout=60_000),
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        config = call_kwargs["config"]
        assert config.http_options is not None
        assert config.http_options.timeout == 60_000


def test_timeout_in_client_args_routed_to_http_options() -> None:
    """Test that timeout in client_args is converted to HttpOptions at client init."""
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", timeout=30.0)
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert "http_options" in call_kwargs
        assert call_kwargs["http_options"].timeout == 30_000


def test_timeout_in_client_args_does_not_override_explicit_http_options() -> None:
    """Test that explicit http_options timeout takes precedence over client_args timeout."""
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(
            api_key="test-key",
            timeout=30.0,
            http_options=types.HttpOptions(timeout=10_000),
        )
        mock_client.assert_called_once()
        call_kwargs = mock_client.call_args[1]
        assert call_kwargs["http_options"].timeout == 10_000


@pytest.mark.parametrize(
    ("gemini_finish_reason", "expected_finish_reason"),
    [
        (types.FinishReason.STOP, "stop"),
        (types.FinishReason.MAX_TOKENS, "length"),
        (types.FinishReason.SAFETY, "content_filter"),
        (types.FinishReason.OTHER, None),
        (None, None),
    ],
)
def test_streaming_chunk_maps_finish_reason(
    gemini_finish_reason: types.FinishReason | None, expected_finish_reason: str | None
) -> None:
    chunk = _create_openai_chunk_from_google_chunk(
        _make_gemini_response([types.Part(text="Hello")], gemini_finish_reason)
    )

    assert chunk.choices[0].finish_reason == expected_finish_reason
    assert chunk.choices[0].delta.content == "Hello"


def test_streaming_chunk_emits_finish_reason_for_filtered_chunk_without_content() -> None:
    chunk = _create_openai_chunk_from_google_chunk(_make_gemini_response(None, types.FinishReason.SAFETY))

    assert chunk.choices[0].finish_reason == "content_filter"
    assert chunk.choices[0].delta.content is None
    assert chunk.choices[0].delta.refusal == "Response blocked by Gemini content filtering."


def test_streaming_chunk_maps_prompt_block_to_refusal() -> None:
    chunk = _create_openai_chunk_from_google_chunk(_make_gemini_prompt_block(types.BlockedReason.SAFETY))

    assert chunk.choices[0].finish_reason == "content_filter"
    assert chunk.choices[0].delta.content is None
    assert chunk.choices[0].delta.refusal == "Response blocked by Gemini content filtering."


def test_streaming_prompt_block_has_one_terminal_refusal() -> None:
    responses = [
        types.GenerateContentResponse(candidates=None),
        _make_gemini_prompt_block(types.BlockedReason.SAFETY),
    ]

    chunks = [_create_openai_chunk_from_google_chunk(response) for response in responses]

    assert [choice.finish_reason for chunk in chunks for choice in chunk.choices if choice.finish_reason] == [
        "content_filter"
    ]
    assert [choice.delta.refusal for chunk in chunks for choice in chunk.choices if choice.delta.refusal] == [
        "Response blocked by Gemini content filtering."
    ]


def test_streaming_chunk_without_candidate_or_prompt_block_remains_nonterminal() -> None:
    chunk = _create_openai_chunk_from_google_chunk(types.GenerateContentResponse(candidates=None))

    assert chunk.choices[0].finish_reason is None
    assert chunk.choices[0].delta.refusal is None


@pytest.mark.parametrize(
    ("gemini_finish_reason", "expected_finish_reason"),
    [
        (types.FinishReason.MAX_TOKENS, "length"),
        (types.FinishReason.SAFETY, "content_filter"),
        (types.FinishReason.STOP, "tool_calls"),
        (None, None),
    ],
)
def test_streaming_chunk_truncation_and_filtering_override_tool_calls(
    gemini_finish_reason: types.FinishReason | None, expected_finish_reason: str | None
) -> None:
    response = _make_gemini_response(
        [types.Part(function_call=types.FunctionCall(name="search_web", args={"query": "test"}))],
        gemini_finish_reason,
    )

    chunk = _create_openai_chunk_from_google_chunk(response)

    assert chunk.choices[0].finish_reason == expected_finish_reason
    assert chunk.choices[0].delta.tool_calls is not None


@pytest.mark.asyncio
async def test_acompletion_raises_length_error_for_truncated_structured_output() -> None:
    """Regression test for #1196: Gemini truncation must raise LengthFinishReasonError instead of
    surfacing as a malformed JSON ValidationError from structured output parsing."""
    truncated_response = _make_gemini_response([types.Part(text='{"answer": "trunca')], types.FinishReason.MAX_TOKENS)

    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_genai:
        mock_genai.return_value.aio.models.generate_content = AsyncMock(return_value=truncated_response)
        provider = GeminiProvider(api_key="test-api-key")

        with pytest.raises(LengthFinishReasonError):
            await provider.acompletion(
                model="gemini-2.5-flash",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=StructuredAnswer,
            )


@pytest.mark.asyncio
async def test_acompletion_raises_content_filter_error_for_filtered_structured_output() -> None:
    filtered_response = _make_gemini_response(None, types.FinishReason.SAFETY)

    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_genai:
        mock_genai.return_value.aio.models.generate_content = AsyncMock(return_value=filtered_response)
        provider = GeminiProvider(api_key="test-api-key")

        with pytest.raises(ContentFilterFinishReasonError):
            await provider.acompletion(
                model="gemini-2.5-flash",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=StructuredAnswer,
            )


@pytest.mark.asyncio
async def test_service_tier_is_forwarded_to_generate_content_config() -> None:
    """A typed service_tier must still reach GenerateContentConfig, which models it natively."""
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-key")
        await provider._acompletion(
            CompletionParams(
                model_id="gemini-pro",
                messages=[{"role": "user", "content": "Hello"}],
                service_tier="flex",
            ),
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        assert call_kwargs["config"].service_tier == types.ServiceTier.FLEX


@pytest.mark.asyncio
async def test_service_tier_omitted_when_not_requested() -> None:
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=[{"role": "user", "content": "Hello"}]),
        )

        _, call_kwargs = mock_genai.return_value.aio.models.generate_content.call_args
        assert call_kwargs["config"].service_tier is None


def test_convert_messages_file_uri_takes_its_mime_type_from_the_filename() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
                        "filename": "report.pdf",
                    },
                },
            ],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == "https://generativelanguage.googleapis.com/v1beta/files/abc123"
    assert parts[0].file_data.mime_type == "application/pdf"


def test_messages_url_document_without_extension_reaches_gemini_as_pdf() -> None:
    params = MessagesParams(
        model="gemini-2.5-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "document", "source": {"type": "url", "url": "https://example.com/download?id=7"}},
                ],
            }
        ],
        max_tokens=1024,
    )

    formatted_messages, _ = _convert_messages(messages_params_to_completion_params(params)["messages"])

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts[0].file_data is not None
    assert parts[0].file_data.file_uri == "https://example.com/download?id=7"
    assert parts[0].file_data.mime_type == "application/pdf"


def test_convert_messages_file_uri_without_a_usable_filename_falls_back_to_octet_stream() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
                        "filename": "report",
                    },
                },
            ],
        }
    ]

    formatted_messages, _ = _convert_messages(messages)

    parts = formatted_messages[0].parts
    assert parts is not None
    assert parts[0].file_data is not None
    assert parts[0].file_data.mime_type == "application/octet-stream"


def _make_function_call_response(finish_reason: types.FinishReason | None) -> types.GenerateContentResponse:
    return _make_gemini_response(
        [types.Part(function_call=types.FunctionCall(name="get_weather", args={"location": "Paris"}))],
        finish_reason,
    )


@pytest.mark.parametrize(
    ("final_parts", "gemini_finish_reason", "expected_finish_reason"),
    [
        (None, types.FinishReason.STOP, "tool_calls"),
        ([types.Part(text="")], types.FinishReason.STOP, "tool_calls"),
        (None, types.FinishReason.MAX_TOKENS, "length"),
        (None, types.FinishReason.SAFETY, "content_filter"),
        ([types.Part(text="")], None, None),
    ],
)
def test_streaming_finish_reason_after_tool_call_in_earlier_chunk(
    final_parts: list[types.Part] | None,
    gemini_finish_reason: types.FinishReason | None,
    expected_finish_reason: str | None,
) -> None:
    tool_call_counter: list[int] = [0]

    tool_chunk = _create_openai_chunk_from_google_chunk(_make_function_call_response(None), tool_call_counter)
    final_chunk = _create_openai_chunk_from_google_chunk(
        _make_gemini_response(final_parts, gemini_finish_reason), tool_call_counter
    )

    assert tool_chunk.choices[0].delta.tool_calls is not None
    assert tool_chunk.choices[0].finish_reason is None
    assert final_chunk.choices[0].delta.tool_calls is None
    assert final_chunk.choices[0].finish_reason == expected_finish_reason


def test_streaming_finish_reason_tool_call_and_stop_in_same_chunk() -> None:
    chunk = _create_openai_chunk_from_google_chunk(_make_function_call_response(types.FinishReason.STOP), [0])

    assert chunk.choices[0].delta.tool_calls is not None
    assert chunk.choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    ("gemini_finish_reason", "expected_finish_reason"),
    [
        (types.FinishReason.STOP, "stop"),
        (types.FinishReason.MAX_TOKENS, "length"),
    ],
)
def test_streaming_finish_reason_without_tool_calls_is_unchanged(
    gemini_finish_reason: types.FinishReason, expected_finish_reason: str
) -> None:
    tool_call_counter: list[int] = [0]

    _create_openai_chunk_from_google_chunk(_make_gemini_response([types.Part(text="Hello")], None), tool_call_counter)
    final_chunk = _create_openai_chunk_from_google_chunk(
        _make_gemini_response(None, gemini_finish_reason), tool_call_counter
    )

    assert final_chunk.choices[0].finish_reason == expected_finish_reason


@pytest.mark.asyncio
async def test_streaming_via_acompletion_reports_tool_calls_when_stop_arrives_later() -> None:
    raw_chunks = [_make_function_call_response(None), _make_gemini_response(None, types.FinishReason.STOP)]

    with mock_gemini_provider() as mock_genai:
        mock_client = mock_genai.return_value
        mock_client.aio.models.generate_content_stream = AsyncMock(return_value=_async_iter_chunks(raw_chunks))

        provider = GeminiProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=[{"role": "user", "content": "Weather?"}], stream=True)
        )

        assert not isinstance(result, ChatCompletion)
        finish_reasons = [chunk.choices[0].finish_reason async for chunk in result]

    assert finish_reasons == [None, "tool_calls"]


def test_streaming_via_sync_completion_reports_tool_calls_when_stop_arrives_later() -> None:
    raw_chunks = [_make_function_call_response(None), _make_gemini_response(None, types.FinishReason.STOP)]

    with mock_gemini_provider() as mock_genai:
        mock_client = mock_genai.return_value
        mock_client.aio.models.generate_content_stream = AsyncMock(return_value=_async_iter_chunks(raw_chunks))

        provider = GeminiProvider(api_key="test-api-key")
        result = provider.completion(
            model="gemini-pro", messages=[{"role": "user", "content": "Weather?"}], stream=True
        )

        assert not isinstance(result, ChatCompletion)
        finish_reasons = [chunk.choices[0].finish_reason for chunk in result]

    assert finish_reasons == [None, "tool_calls"]


def test_convert_messages_folds_developer_and_list_system_messages_into_the_instruction() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": [{"type": "text", "text": "Answer in "}, {"type": "text", "text": "French."}]},
        {"role": "user", "content": "Hi"},
    ]

    contents, system_instruction = _convert_messages(messages)

    assert system_instruction == "Be brief.\nAnswer in French."
    assert [content.role for content in contents] == ["user"]


_WEATHER_FUNCTION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}


@pytest.mark.parametrize(
    ("tools", "tool_choice", "expected_mode"),
    [
        ([_WEATHER_FUNCTION_TOOL, {"google_search": {}}], None, None),
        ([_WEATHER_FUNCTION_TOOL, {"code_execution": {}}], "auto", "AUTO"),
    ],
)
@pytest.mark.asyncio
async def test_built_in_tools_beside_functions_enable_server_side_tool_invocations(
    tools: list[dict[str, Any]], tool_choice: str | None, expected_mode: str | None
) -> None:
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="gemini-pro",
                messages=[{"role": "user", "content": "Hello"}],
                tools=tools,
                tool_choice=tool_choice,
            )
        )

        tool_config = mock_genai.return_value.aio.models.generate_content.call_args.kwargs["config"].tool_config

    assert tool_config.include_server_side_tool_invocations is True
    mode = tool_config.function_calling_config.mode.value if tool_config.function_calling_config else None
    assert mode == expected_mode


@pytest.mark.parametrize("tools", [[_WEATHER_FUNCTION_TOOL], [{"google_search": {}}]])
@pytest.mark.asyncio
async def test_functions_or_built_in_tools_alone_leave_server_side_tool_invocations_off(
    tools: list[dict[str, Any]],
) -> None:
    with mock_gemini_provider() as mock_genai:
        provider = GeminiProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="gemini-pro", messages=[{"role": "user", "content": "Hello"}], tools=tools)
        )

        tool_config = mock_genai.return_value.aio.models.generate_content.call_args.kwargs["config"].tool_config

    assert tool_config is None


@pytest.mark.parametrize(
    ("name", "expected_id"),
    [
        ("models/gemini-2.5-flash", "gemini-2.5-flash"),
        ("publishers/google/models/gemini-2.5-flash", "gemini-2.5-flash"),
        ("tunedModels/my-tuned-model", "tunedModels/my-tuned-model"),
        ("publishers/meta/models/llama-4", "publishers/meta/models/llama-4"),
        ("gemini-2.5-flash", "gemini-2.5-flash"),
        (None, "Unknown"),
    ],
)
def test_convert_models_list_strips_resource_prefix(name: str | None, expected_id: str) -> None:
    models = _convert_models_list([types.Model(name=name)])

    assert [model.id for model in models] == [expected_id]
    assert models[0].owned_by == "google"


@pytest.mark.asyncio
async def test_alist_models_follows_every_page() -> None:
    requested_tokens: list[str | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        page_token = request.url.params.get("pageToken")
        requested_tokens.append(page_token)
        start, count = (0, 50) if page_token is None else (50, 15)
        body: dict[str, object] = {"models": [{"name": f"models/fake-{start + i}"} for i in range(count)]}
        if page_token is None:
            body["nextPageToken"] = "page-2"
        return httpx.Response(200, json=body)

    provider = GeminiProvider(
        api_key="test-api-key",
        http_options=types.HttpOptions(async_client_args={"transport": httpx.MockTransport(handler)}),
    )
    models = await provider.alist_models()
    await provider.client.aio.aclose()

    assert len(models) == 65
    assert models[0].id == "fake-0"
    assert models[-1].id == "fake-64"
    assert requested_tokens == [None, "page-2"]


@pytest.mark.asyncio
async def test_alist_models_skips_past_a_page_with_no_models() -> None:
    pages: dict[str | None, dict[str, object]] = {
        None: {"models": [{"name": "models/fake-1"}], "nextPageToken": "page-2"},
        "page-2": {"models": [], "nextPageToken": "page-3"},
        "page-3": {"models": [{"name": "models/fake-3"}]},
    }
    requested_tokens: list[str | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        page_token = request.url.params.get("pageToken")
        requested_tokens.append(page_token)
        return httpx.Response(200, json=pages[page_token])

    provider = GeminiProvider(
        api_key="test-api-key",
        http_options=types.HttpOptions(async_client_args={"transport": httpx.MockTransport(handler)}),
    )
    models = await provider.alist_models()
    await provider.client.aio.aclose()

    assert [model.id for model in models] == ["fake-1", "fake-3"]
    assert requested_tokens == [None, "page-2", "page-3"]


@pytest.mark.asyncio
async def test_alist_models_stops_after_last_page() -> None:
    requested_tokens: list[str | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requested_tokens.append(request.url.params.get("pageToken"))
        return httpx.Response(200, json={"models": [{"name": "models/fake-0"}]})

    provider = GeminiProvider(
        api_key="test-api-key",
        http_options=types.HttpOptions(async_client_args={"transport": httpx.MockTransport(handler)}),
    )
    models = await provider.alist_models()
    await provider.client.aio.aclose()

    assert [model.id for model in models] == ["fake-0"]
    assert requested_tokens == [None]


PCM_FRAMES = b"\x00\x01\x02\x03\x04\x05\x06\x07"


def _audio_response(data: bytes | None = PCM_FRAMES, mime_type: str = "audio/L16;codec=pcm;rate=24000") -> Any:
    part = (
        types.Part(inline_data=types.Blob(data=data, mime_type=mime_type)) if data is not None else types.Part(text="")
    )
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=[part]), finish_reason=types.FinishReason.STOP)
        ]
    )


@contextmanager
def _mock_speech_client(response: Any) -> Any:
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_genai:
        generate = AsyncMock(return_value=response)
        mock_genai.return_value.aio.models.generate_content = generate
        yield generate


@pytest.mark.asyncio
async def test_speech_asks_generate_content_for_audio_with_the_prebuilt_voice() -> None:
    with _mock_speech_client(_audio_response()) as generate:
        provider = GeminiProvider(api_key="test-key")
        await provider._aspeech(
            AudioSpeechParams(model_id="gemini-2.5-flash-preview-tts", input="Say cheerfully: hi", voice="Kore")
        )

    generate.assert_awaited_once()
    call = generate.call_args.kwargs
    assert call["model"] == "gemini-2.5-flash-preview-tts"
    assert call["contents"] == "Say cheerfully: hi"
    config = call["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.response_modalities == ["AUDIO"]
    assert config.speech_config == types.SpeechConfig(
        voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore"))
    )


@pytest.mark.asyncio
async def test_speech_wraps_pcm_in_a_wav_container_at_the_reported_rate_by_default() -> None:
    with _mock_speech_client(_audio_response(mime_type="audio/L16;codec=pcm;rate=16000")):
        provider = GeminiProvider(api_key="test-key")
        result = await provider._aspeech(
            AudioSpeechParams(model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore")
        )

    with wave.open(io.BytesIO(result), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert handle.readframes(handle.getnframes()) == PCM_FRAMES


@pytest.mark.asyncio
async def test_speech_wav_falls_back_to_24khz_when_the_mime_type_has_no_rate() -> None:
    with _mock_speech_client(_audio_response(mime_type="audio/pcm")):
        provider = GeminiProvider(api_key="test-key")
        result = await provider._aspeech(
            AudioSpeechParams(
                model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore", response_format="wav"
            )
        )

    with wave.open(io.BytesIO(result), "rb") as handle:
        assert handle.getframerate() == 24000


@pytest.mark.asyncio
async def test_speech_pcm_returns_the_raw_samples() -> None:
    with _mock_speech_client(_audio_response()):
        provider = GeminiProvider(api_key="test-key")
        result = await provider._aspeech(
            AudioSpeechParams(
                model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore", response_format="pcm"
            )
        )

    assert result == PCM_FRAMES


@pytest.mark.asyncio
async def test_speech_forwards_extra_kwargs_into_the_generation_config() -> None:
    with _mock_speech_client(_audio_response()) as generate:
        provider = GeminiProvider(api_key="test-key")
        await provider._aspeech(
            AudioSpeechParams(model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore"),
            temperature=0.2,
        )

    assert generate.call_args.kwargs["config"].temperature == 0.2


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["mp3", "opus", "aac", "flac"])
async def test_speech_rejects_formats_gemini_does_not_encode(response_format: str) -> None:
    with _mock_speech_client(_audio_response()) as generate:
        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(UnsupportedParameterError, match="response_format") as excinfo:
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="gemini-2.5-flash-preview-tts",
                    input="hello",
                    voice="Kore",
                    response_format=response_format,  # type: ignore[arg-type]
                )
            )

    assert response_format in str(excinfo.value)
    generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "value"), [("instructions", "Speak slowly"), ("speed", 1.5)])
async def test_speech_rejects_instructions_and_speed(field: str, value: Any) -> None:
    with _mock_speech_client(_audio_response()) as generate:
        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(UnsupportedParameterError, match=field):
            await provider._aspeech(
                AudioSpeechParams(
                    model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore", **{field: value}
                )
            )

    generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        _audio_response(data=None),
        _audio_response(mime_type="image/png"),
        types.GenerateContentResponse(candidates=[]),
        types.GenerateContentResponse(
            candidates=[types.Candidate(content=None, finish_reason=types.FinishReason.SAFETY)],
            prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.SAFETY),
        ),
    ],
    ids=["text-part-only", "non-audio-blob", "no-candidates", "blocked"],
)
async def test_speech_raises_when_the_reply_carries_no_audio(response: Any) -> None:
    with _mock_speech_client(response):
        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(ProviderError, match="returned no audio"):
            await provider._aspeech(
                AudioSpeechParams(model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore")
            )


@pytest.mark.asyncio
async def test_speech_moves_timeout_onto_http_options() -> None:
    with _mock_speech_client(_audio_response()) as generate:
        provider = GeminiProvider(api_key="test-key")
        await provider._aspeech(
            AudioSpeechParams(model_id="gemini-2.5-flash-preview-tts", input="hello", voice="Kore"), timeout=2.5
        )

    config = generate.call_args.kwargs["config"]
    assert config.http_options is not None
    assert config.http_options.timeout == 2500


def test_gemini_keeps_the_api_key_off_cross_origin_redirects() -> None:
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key")

    http_options = mock_client.call_args[1]["http_options"]
    assert http_options.client_args["event_hooks"]["request"] == [request_hook("x-goog-api-key")]
    assert http_options.async_client_args["event_hooks"]["request"] == [async_request_hook("x-goog-api-key")]
    assert http_options.async_client_args["max_redirects"] == 1


def test_gemini_redirect_guard_keeps_caller_client_args() -> None:
    async def caller_hook(request: httpx.Request) -> None:
        return None

    caller_options = types.HttpOptions(
        client_args={"trust_env": False},
        async_client_args={"max_redirects": 5, "event_hooks": {"request": [caller_hook]}},
    )
    with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
        GeminiProvider(api_key="test-key", http_options=caller_options)

    http_options = mock_client.call_args[1]["http_options"]
    assert http_options.client_args["trust_env"] is False
    assert http_options.async_client_args["max_redirects"] == 5
    assert http_options.async_client_args["event_hooks"]["request"] == [
        caller_hook,
        async_request_hook("x-goog-api-key"),
    ]
    assert caller_options.client_args == {"trust_env": False}
    assert caller_options.async_client_args == {"max_redirects": 5, "event_hooks": {"request": [caller_hook]}}


def test_gemini_redirect_guard_covers_caller_httpx_clients() -> None:
    sync_client = httpx.Client()
    async_client = httpx.AsyncClient()
    caller_options = types.HttpOptions(httpx_client=sync_client, httpx_async_client=async_client)
    try:
        with patch("any_llm.providers.gemini.gemini.genai.Client") as mock_client:
            GeminiProvider(api_key="test-key", http_options=caller_options)
            GeminiProvider(api_key="test-key", http_options=caller_options)

        http_options = mock_client.call_args[1]["http_options"]
        assert sync_client.event_hooks["request"] == [request_hook("x-goog-api-key")]
        assert async_client.event_hooks["request"] == [async_request_hook("x-goog-api-key")]
        assert http_options.client_args is None
        assert http_options.async_client_args is None
    finally:
        sync_client.close()
        asyncio.run(async_client.aclose())


_MARSEILLE_CITATION = {
    "type": "url_citation",
    "url_citation": {"url": "https://example.com/marseille", "title": "Marseille"},
}


def _grounded_response_with_citations(
    grounding_metadata: types.GroundingMetadata | None = None,
) -> types.GenerateContentResponse:
    if grounding_metadata is None:
        grounding_metadata = types.GroundingMetadata(
            grounding_chunks=[
                types.GroundingChunk(
                    web=types.GroundingChunkWeb(uri="https://example.com/marseille", title="Marseille")
                )
            ]
        )
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=[types.Part(text="Grounded.")], role="model"),
                finish_reason=types.FinishReason.STOP,
                grounding_metadata=grounding_metadata,
            )
        ]
    )


def test_convert_response_carries_grounding_sources_as_annotations() -> None:
    message = _convert_response_to_response_dict(_grounded_response_with_citations())["choices"][0]["message"]

    assert message["annotations"] == [_MARSEILLE_CITATION]


def test_convert_completion_response_exposes_grounding_annotations() -> None:
    response_dict = _convert_response_to_response_dict(_grounded_response_with_citations())
    completion = GoogleProvider._convert_completion_response((response_dict, "gemini-3.5-flash"))

    assert completion.choices[0].message.annotations == [_MARSEILLE_CITATION]


def test_stream_chunk_carries_grounding_sources_as_annotations() -> None:
    chunk = _create_openai_chunk_from_google_chunk(_grounded_response_with_citations())

    assert chunk.choices[0].delta.annotations == [_MARSEILLE_CITATION]


def test_grounding_annotations_skip_chunks_without_uri_and_fall_back_to_uri_title() -> None:
    metadata = types.GroundingMetadata(
        grounding_chunks=[
            types.GroundingChunk(web=types.GroundingChunkWeb(title="No URI")),
            types.GroundingChunk(),
            types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://example.com/untitled")),
        ]
    )

    message = _convert_response_to_response_dict(_grounded_response_with_citations(metadata))["choices"][0]["message"]

    assert message["annotations"] == [
        {
            "type": "url_citation",
            "url_citation": {"url": "https://example.com/untitled", "title": "https://example.com/untitled"},
        }
    ]


def test_grounding_without_web_sources_leaves_annotations_unset() -> None:
    metadata = types.GroundingMetadata(web_search_queries=["marseille"])

    message = _convert_response_to_response_dict(_grounded_response_with_citations(metadata))["choices"][0]["message"]
    chunk = _create_openai_chunk_from_google_chunk(_grounded_response_with_citations(metadata))

    assert message["annotations"] is None
    assert chunk.choices[0].delta.annotations is None


def test_ungrounded_response_leaves_annotations_unset() -> None:
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=[types.Part(text="Plain.")], role="model"),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )

    message = _convert_response_to_response_dict(response)["choices"][0]["message"]
    chunk = _create_openai_chunk_from_google_chunk(response)

    assert message["annotations"] is None
    assert chunk.choices[0].delta.annotations is None


def test_stream_chunk_without_candidates_has_no_annotations() -> None:
    chunk = _create_openai_chunk_from_google_chunk(types.GenerateContentResponse(candidates=[]))

    assert all(choice.delta.annotations is None for choice in chunk.choices)


@pytest.mark.parametrize("cached_tokens", [None, 0, 80])
def test_usage_preserves_reported_cached_tokens(cached_tokens: int | None) -> None:
    response = _make_gemini_response([types.Part(text="Hello!")], types.FinishReason.STOP)
    response.model_version = "gemini-2.5-flash"
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100,
        candidates_token_count=50,
        total_token_count=150,
        cached_content_token_count=cached_tokens,
    )

    usage = _convert_response_to_response_dict(response)["usage"]
    chunk = _create_openai_chunk_from_google_chunk(response)

    assert usage["prompt_tokens"] == 100
    assert chunk.usage is not None
    assert chunk.usage.prompt_tokens == 100
    if cached_tokens is None:
        assert "prompt_tokens_details" not in usage
        assert chunk.usage.prompt_tokens_details is None
    else:
        assert usage["prompt_tokens_details"].cached_tokens == cached_tokens
        assert chunk.usage.prompt_tokens_details is not None
        assert chunk.usage.prompt_tokens_details.cached_tokens == cached_tokens
