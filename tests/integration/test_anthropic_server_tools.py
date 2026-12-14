import os
from collections.abc import AsyncIterator
from typing import Any

import pytest

from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.providers.anthropic.anthropic import AnthropicProvider
from any_llm.types.completion import ChatCompletion
from any_llm.utils.streaming import accumulate_chunks
from tests.constants import EXPECTED_PROVIDERS

_SERVER_TOOL_CASES = [
    pytest.param(
        {"type": "web_search_20250305", "name": "web_search", "max_uses": 1},
        ("web_search",),
        ("web_search_tool_result",),
        "Use web search once to find the Mozilla AI any-llm GitHub repository, then summarize what it is.",
        id="web_search",
    ),
    # The 20250825 code execution tool can invoke its Bash and text editor subtools.
    pytest.param(
        {"type": "code_execution_20250825", "name": "code_execution"},
        ("code_execution", "bash_code_execution", "text_editor_code_execution"),
        (
            "code_execution_tool_result",
            "bash_code_execution_tool_result",
            "text_editor_code_execution_tool_result",
        ),
        "Use code execution to calculate 17 * 23, then state the result.",
        id="code_execution",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize(("tool", "server_tool_names", "result_types", "prompt"), _SERVER_TOOL_CASES)
async def test_server_tools_survive_chat_conversion(
    stream: bool,
    tool: dict[str, Any],
    server_tool_names: tuple[str, ...],
    result_types: tuple[str, ...],
    prompt: str,
) -> None:
    try:
        provider = AnthropicProvider(max_retries=0, timeout=120)
    except MissingApiKeyError:
        if LLMProvider.ANTHROPIC in EXPECTED_PROVIDERS:
            raise
        pytest.skip("ANTHROPIC_API_KEY is not configured")

    try:
        result = await provider.acompletion(
            model=os.environ.get("ANTHROPIC_SERVER_TOOL_TEST_MODEL", "claude-haiku-4-5"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            extra_body={"tools": [tool]},
            stream=stream,
        )

        if stream:
            assert isinstance(result, AsyncIterator)
            chunks = [chunk async for chunk in result]
            assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks if chunk.choices)
            completion = accumulate_chunks(chunks)
        else:
            assert isinstance(result, ChatCompletion)
            completion = result

        message = completion.choices[0].message
        assert message.content
        assert message.tool_calls is None
        extra_content = message.extra_content or {}
        blocks = extra_content.get("anthropic", {}).get("content_blocks", [])
        assert any(
            block["type"] == "server_tool_use" and block["name"] in server_tool_names and block["input"]
            for block in blocks
        )
        assert any(block["type"] in result_types for block in blocks)
    finally:
        await provider.client.close()
