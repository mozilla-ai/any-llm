import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock, patch

import pytest

from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.sagemaker.sagemaker import SagemakerProvider
from any_llm.providers.sagemaker.utils import (
    _convert_params,
    _convert_response,
    _create_openai_chunk_from_sagemaker_chunk,
)
from any_llm.types.completion import ChatCompletion, CompletionParams


def test_per_request_timeout_is_declared_unsupported() -> None:
    """SageMaker serializes completion kwargs into the request body, so the base class rejects a timeout."""
    assert SagemakerProvider.TIMEOUT_SUPPORT == "unsupported"


def test_convert_params_forwards_zero_temperature() -> None:
    """temperature=0.0 asks for greedy decoding and must not be dropped as a falsy value."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], temperature=0.0),
        {},
    )

    assert result["temperature"] == 0.0


def test_convert_params_forwards_zero_top_p() -> None:
    """top_p=0.0 is inside the documented range, so it must reach the request body."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], top_p=0.0),
        {},
    )

    assert result["top_p"] == 0.0


def test_convert_params_omits_unset_sampling_params() -> None:
    """Params the caller never set stay absent so the model applies its own defaults."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}]),
        {},
    )

    assert "temperature" not in result
    assert "top_p" not in result


@pytest.mark.parametrize(("stop", "expected"), [("END", ["END"]), (["END", "STOP"], ["END", "STOP"])])
def test_convert_params_sends_stop_as_a_list(stop: str | list[str], expected: list[str]) -> None:
    """TGI reads stop as a list of strings, so a single stop string is wrapped."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], stop=stop),
        {},
    )

    assert result["stop"] == expected


def _event(payload: dict[str, Any]) -> dict[str, Any]:
    return {"PayloadPart": {"Bytes": json.dumps(payload).encode("utf-8")}}


def test_stream_chunk_preserves_tool_call_delta() -> None:
    event = _event(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
    )
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].id == "call_1"
    assert tool_calls[0].function is not None
    assert tool_calls[0].function.name == "get_weather"
    assert tool_calls[0].function.arguments == '{"city": "Paris"}'


def test_stream_chunk_argument_fragment_and_tool_calls_finish_reason() -> None:
    fragment = _event({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(fragment, "m")
    assert chunk is not None
    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].id is None
    assert tool_calls[0].function is not None
    assert tool_calls[0].function.arguments == '"Paris"}'

    final = _event({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    last = _create_openai_chunk_from_sagemaker_chunk(final, "m")
    assert last is not None
    assert last.choices[0].finish_reason == "tool_calls"
    assert last.choices[0].delta.tool_calls is None


def test_stream_chunk_without_function_keeps_index() -> None:
    event = _event({"choices": [{"delta": {"tool_calls": [{"id": "call_2"}]}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].index == 0
    assert tool_calls[0].function is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("length", "length"), ("tool_calls", "tool_calls"), ("stop", "stop"), ("content_filter", "stop"), (None, None)],
)
def test_stream_chunk_maps_choices_finish_reason(raw: str | None, expected: str | None) -> None:
    event = _event({"choices": [{"delta": {"content": "hi"}, "finish_reason": raw}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    assert chunk.choices[0].finish_reason == expected
    assert chunk.choices[0].delta.content == "hi"
    assert chunk.choices[0].delta.tool_calls is None


def test_stream_chunk_preserves_nonzero_tool_call_index() -> None:
    event = _event({"choices": [{"delta": {"tool_calls": [{"index": 2, "function": {"arguments": "{}"}}]}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].index == 2


def test_stream_chunk_keeps_supplied_tool_call_type_without_function() -> None:
    event = _event({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_3", "type": "function"}]}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].type == "function"
    assert tool_calls[0].function is None


def test_stream_chunk_tool_call_type_is_none_without_type_or_function() -> None:
    event = _event({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_4"}]}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    tool_calls = chunk.choices[0].delta.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].type is None


def test_stream_chunk_is_finished_keeps_tool_calls_finish_reason() -> None:
    event = _event({"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "is_finished": True})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    assert chunk.choices[0].finish_reason == "tool_calls"


def test_stream_chunk_is_finished_defaults_to_stop() -> None:
    event = _event({"token": {"text": "done"}, "is_finished": True})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    assert chunk.choices[0].finish_reason == "stop"


def test_stream_chunk_uses_payload_id_and_created() -> None:
    event = _event({"id": "chatcmpl-abc", "created": 1700000000, "choices": [{"delta": {"content": "hi"}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    assert chunk.id == "chatcmpl-abc"
    assert chunk.created == 1700000000


def test_stream_chunk_keeps_a_usage_only_chunk_without_choices() -> None:
    """The trailing include_usage chunk has no choices, so it must not gain an unfinished placeholder choice."""
    event = _event({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    assert chunk.choices == []
    assert chunk.usage is not None
    assert chunk.usage.total_tokens == 5


def test_stream_chunk_falls_back_to_generated_id_and_created() -> None:
    event = _event({"choices": [{"delta": {"content": "hi"}}]})
    chunk = _create_openai_chunk_from_sagemaker_chunk(event, "m")
    assert chunk is not None
    assert chunk.id.startswith("chatcmpl-")
    assert chunk.created > 0


def test_convert_params_keeps_system_messages_in_messages() -> None:
    """The OpenAI chat schema served by SageMaker containers reads system prompts from `messages` only."""
    messages = [
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Be brief."},
    ]
    result = _convert_params(CompletionParams(model_id="model-id", messages=messages), {})

    assert result["messages"] == messages
    assert "system" not in result


@pytest.mark.parametrize(("encoding_format", "expected"), [("float", [0.25, -0.5]), ("base64", "AACAPgAAAL8=")])
def test_embedding_applies_encoding_format(encoding_format: str, expected: list[float] | str) -> None:
    mock_client = Mock()
    mock_client.invoke_endpoint.return_value = {
        "Body": Mock(read=Mock(return_value=json.dumps({"embedding": [0.25, -0.5]})))
    }

    with patch("any_llm.providers.sagemaker.sagemaker.boto3") as mock_boto3:
        mock_boto3.client.return_value = mock_client
        provider = SagemakerProvider()
        response = provider._embedding("my-endpoint", "hi", encoding_format=encoding_format)

    assert json.loads(mock_client.invoke_endpoint.call_args.kwargs["Body"]) == {"inputs": "hi"}
    assert response.data[0].embedding == expected


def test_embedding_rejects_unknown_encoding_format() -> None:
    mock_client = Mock()

    with patch("any_llm.providers.sagemaker.sagemaker.boto3") as mock_boto3:
        mock_boto3.client.return_value = mock_client
        provider = SagemakerProvider()
        with pytest.raises(UnsupportedParameterError, match="encoding_format='int8'"):
            provider._embedding("my-endpoint", "hi", encoding_format="int8")

    mock_client.invoke_endpoint.assert_not_called()


def _stream_with_body(parts: list[bytes], **params: Any) -> tuple[list[Any], dict[str, Any]]:
    """Run a streaming completion against a mocked runtime; return the chunks and the request body."""
    with patch.object(SagemakerProvider, "_verify_and_set_api_key", return_value=None), patch("boto3.client"):
        provider = SagemakerProvider()
    provider.client.invoke_endpoint_with_response_stream.return_value = {
        "Body": [{"PayloadPart": {"Bytes": part}} for part in parts]
    }

    result = provider._completion(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], stream=True, **params)
    )
    chunks = list(result)
    body = json.loads(provider.client.invoke_endpoint_with_response_stream.call_args.kwargs["Body"])
    return chunks, body


def test_stream_request_body_asks_the_container_to_stream() -> None:
    _, body = _stream_with_body([], stream_options={"include_usage": True})

    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}


def test_stream_shares_one_id_and_created_across_chunks_without_a_payload_id() -> None:
    """TGI-style containers stream bare token events, so the provider must not mint an id per chunk."""
    parts = [json.dumps({"token": {"text": t}}).encode() + b"\n" for t in "abc"]
    ticking_clock = iter(range(1000, 2000))

    with patch("any_llm.providers.sagemaker.utils.time", side_effect=lambda: next(ticking_clock)):
        chunks, _ = _stream_with_body(parts)

    assert len(chunks) == 3
    assert len({chunk.id for chunk in chunks}) == 1
    assert len({chunk.created for chunk in chunks}) == 1


def test_stream_keeps_the_payload_id_when_the_container_sends_one() -> None:
    parts = [
        json.dumps({"id": "chatcmpl-abc", "created": 5, "choices": [{"delta": {"content": "a"}}]}).encode() + b"\n"
    ]

    chunks, _ = _stream_with_body(parts)

    assert (chunks[0].id, chunks[0].created) == ("chatcmpl-abc", 5)


def test_stream_parses_server_sent_events_split_across_payload_parts() -> None:
    chunks, _ = _stream_with_body(
        [
            b'data: {"choices": [{"index": 0, "delta": {"content": "Good"}}]}\n\ndata: {"choices": [{"ind',
            b'ex": 0, "delta": {"content": " day"}, "finish_reason": "stop"}]}\n\n',
            b'data: {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}\n\n',
            b"data: [DONE]\n\n",
        ]
    )

    assert "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices) == "Good day"
    assert chunks[1].choices[0].finish_reason == "stop"
    assert chunks[-1].choices == []
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens == 5


@pytest.mark.parametrize(
    "parts",
    [
        [b'{"outputs": [{"text": "a"}]}\n{"outputs": [{"text": "b"}]}\n'],
        [b'{"outputs": ', b'[{"text": "a"}]}\n{"outputs": [{"text": "b"}]}'],
        [b'{"outputs": [{"text": "a"}]}', b'{"outputs": [{"text": "b"}]}'],
    ],
)
def test_stream_parses_json_lines(parts: list[bytes]) -> None:
    chunks, _ = _stream_with_body(parts)

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["a", "b"]


@pytest.mark.parametrize("separator", [b"", b" ", b"\n"])
def test_stream_consumes_every_object_at_any_payload_boundary(separator: bytes) -> None:
    first = '{"generated_text":"café"}'.encode()
    second = b'{"generated_text":"b"}'
    stream = first + separator + second

    for boundary in range(len(stream) + 1):
        chunks, _ = _stream_with_body([stream[:boundary], stream[boundary:]])
        assert [chunk.choices[0].delta.content for chunk in chunks] == ["café", "b"], boundary


@pytest.mark.parametrize("terminated", [False, True])
def test_stream_rejects_oversized_messages(terminated: bool) -> None:
    # Exercise both a growing unfinished message and a complete record in one PayloadPart.
    prefix = b'{"generated_text":"'
    content = "é".encode() * (512 * 1024)
    parts = [prefix + content + b'"}\n'] if terminated else [prefix, content]

    with pytest.raises(ValueError, match=r"SageMaker stream message exceeds .* bytes"):
        _stream_with_body(parts)


def test_stream_limit_applies_to_each_object_in_a_payload_part() -> None:
    content = b"a" * (600 * 1024)
    record = b'{"generated_text":"' + content + b'"}'

    chunks, _ = _stream_with_body([record + record])

    assert [len(chunk.choices[0].delta.content) for chunk in chunks] == [len(content), len(content)]


def test_stream_resumes_after_malformed_lines_and_ignores_incomplete_eof() -> None:
    chunks, _ = _stream_with_body([b'data: n/a\n{"generated_text":"ok"}{"generated_text":'])

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["ok"]


def test_stream_parses_server_sent_events_without_a_space_after_data() -> None:
    chunks, _ = _stream_with_body([b'data:{"generated_text":"ok"}\n\n'])

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["ok"]


def test_stream_skips_a_record_that_is_not_valid_utf8() -> None:
    chunks, _ = _stream_with_body([b'{"generated_text":"\xff"}\n{"generated_text":"ok"}\n'])

    assert [chunk.choices[0].delta.content for chunk in chunks] == ["ok"]


@pytest.mark.parametrize("payload", [b"not json", b"[1, 2]", b"data: [DONE]"])
def test_chunk_conversion_ignores_payloads_that_are_not_json_objects(payload: bytes) -> None:
    assert _create_openai_chunk_from_sagemaker_chunk({"PayloadPart": {"Bytes": payload}}, model="model-id") is None


@pytest.mark.parametrize("body", [[[0.25, -0.5]], [0.25, -0.5]])
def test_embedding_reads_a_bare_list_response(body: list[Any]) -> None:
    """Text Embeddings Inference answers `/invocations` with `[[...]]`, one vector per input."""
    mock_client = Mock()
    mock_client.invoke_endpoint.return_value = {"Body": Mock(read=Mock(return_value=json.dumps(body)))}

    with patch("any_llm.providers.sagemaker.sagemaker.boto3") as mock_boto3:
        mock_boto3.client.return_value = mock_client
        provider = SagemakerProvider()
        response = provider._embedding("my-endpoint", ["hi", "hello there"])

    assert [entry.embedding for entry in response.data] == [[0.25, -0.5], [0.25, -0.5]]
    assert response.usage.prompt_tokens == 3


@pytest.mark.asyncio
async def test_acompletion_stream_reads_events_off_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    read_threads: list[int] = []

    def blocking_events() -> Iterator[dict[str, Any]]:
        for text in ("Good", " day"):
            read_threads.append(threading.get_ident())
            time.sleep(0.1)
            payload = {"choices": [{"index": 0, "delta": {"content": text}}]}
            yield {"PayloadPart": {"Bytes": f"data: {json.dumps(payload)}\n\n".encode()}}

    with patch.object(SagemakerProvider, "_verify_and_set_api_key", return_value=None), patch("boto3.client"):
        provider = SagemakerProvider()
    provider.client.invoke_endpoint_with_response_stream.return_value = {"Body": blocking_events()}

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker_task = asyncio.create_task(ticker())
    result = await provider._acompletion(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], stream=True)
    )
    assert not isinstance(result, ChatCompletion)
    ticks = 0
    chunks = [chunk async for chunk in result]
    ticker_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await ticker_task

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Good day"
    assert read_threads
    assert loop_thread not in read_threads
    assert ticks >= 5


@pytest.mark.asyncio
async def test_aembedding_invokes_the_endpoint_off_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    call_threads: list[int] = []

    def invoke_endpoint(**_: Any) -> dict[str, Any]:
        call_threads.append(threading.get_ident())
        return {"Body": Mock(read=Mock(return_value=json.dumps({"embedding": [0.25, -0.5]})))}

    with patch.object(SagemakerProvider, "_verify_and_set_api_key", return_value=None), patch("boto3.client"):
        provider = SagemakerProvider()
    provider.client.invoke_endpoint.side_effect = invoke_endpoint

    response = await provider._aembedding("my-endpoint", "hi")

    assert response.data[0].embedding == [0.25, -0.5]
    assert call_threads
    assert loop_thread not in call_threads


_USAGE_WITH_DETAILS = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15,
    "prompt_tokens_details": {"cached_tokens": 4},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


def test_convert_response_keeps_cached_and_reasoning_tokens() -> None:
    response = {
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": _USAGE_WITH_DETAILS,
    }

    usage = _convert_response(response, "model").usage

    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_stream_chunk_keeps_cached_and_reasoning_tokens() -> None:
    chunk = _create_openai_chunk_from_sagemaker_chunk(_event({"choices": [], "usage": _USAGE_WITH_DETAILS}), "model")

    assert chunk is not None
    usage = chunk.usage
    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2
