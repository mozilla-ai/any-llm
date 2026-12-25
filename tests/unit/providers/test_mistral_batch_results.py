import json
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest


@pytest.mark.asyncio
async def test_aretrieve_batch_results_success() -> None:
    """Test retrieving batch results with successes and errors from Mistral."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.batch import BatchResult

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-results-123"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="SUCCESS")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 2
        mock_batch_job.completed_requests = 2
        mock_batch_job.succeeded_requests = 1
        mock_batch_job.failed_requests = 1
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = "output-file-123"
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = 1700000200

        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=mock_batch_job)

        success_line = json.dumps(
            {
                "custom_id": "req-1",
                "response": {
                    "status_code": 200,
                    "body": {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "mistral-small-latest",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "Paris"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                    },
                },
            }
        )
        error_line = json.dumps(
            {
                "custom_id": "req-2",
                "error": {"code": "rate_limit", "message": "Rate limit exceeded"},
            }
        )

        mock_response = Mock()
        mock_response.text = f"{success_line}\n{error_line}"
        mocked_mistral.return_value.files.download_async = AsyncMock(return_value=mock_response)

        result = await provider._aretrieve_batch_results("batch-results-123")

        assert isinstance(result, BatchResult)
        assert len(result.results) == 2
        assert result.results[0].custom_id == "req-1"
        assert result.results[0].result is not None
        assert result.results[0].result.id == "chatcmpl-1"
        assert result.results[1].custom_id == "req-2"
        assert result.results[1].error is not None
        assert result.results[1].error.code == "rate_limit"


@pytest.mark.asyncio
async def test_aretrieve_batch_results_not_completed() -> None:
    """Test that BatchNotCompleteError is raised for non-completed Mistral batch."""
    pytest.importorskip("mistralai")
    from any_llm.exceptions import BatchNotCompleteError
    from any_llm.providers.mistral.mistral import MistralProvider

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-not-done"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="RUNNING")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 10
        mock_batch_job.completed_requests = 3
        mock_batch_job.succeeded_requests = 3
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = None
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = None

        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=mock_batch_job)

        with pytest.raises(BatchNotCompleteError) as exc_info:
            await provider._aretrieve_batch_results("batch-not-done")

        assert exc_info.value.batch_id == "batch-not-done"


@pytest.mark.asyncio
async def test_aretrieve_batch_results_empty_output() -> None:
    """Test retrieving results when there is no output file."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.batch import BatchResult

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-empty"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="SUCCESS")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 0
        mock_batch_job.completed_requests = 0
        mock_batch_job.succeeded_requests = 0
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = None
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = 1700000200

        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=mock_batch_job)

        result = await provider._aretrieve_batch_results("batch-empty")

        assert isinstance(result, BatchResult)
        assert len(result.results) == 0


@pytest.mark.asyncio
async def test_aretrieve_batch_results_skips_empty_lines() -> None:
    """Test that empty lines in the JSONL output are skipped."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.batch import BatchResult

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-empty-lines"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="SUCCESS")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 1
        mock_batch_job.completed_requests = 1
        mock_batch_job.succeeded_requests = 1
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = "output-file-123"
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = 1700000200

        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=mock_batch_job)

        line1 = json.dumps(
            {
                "custom_id": "req-1",
                "response": {
                    "status_code": 200,
                    "body": {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "mistral-small-latest",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                    },
                },
            }
        )
        line2 = json.dumps(
            {
                "custom_id": "req-2",
                "response": {
                    "status_code": 200,
                    "body": {
                        "id": "chatcmpl-2",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "mistral-small-latest",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                    },
                },
            }
        )
        mock_response = Mock()
        mock_response.text = f"{line1}\n  \n{line2}"
        mocked_mistral.return_value.files.download_async = AsyncMock(return_value=mock_response)

        result = await provider._aretrieve_batch_results("batch-empty-lines")

        assert isinstance(result, BatchResult)
        assert len(result.results) == 2
        assert result.results[0].custom_id == "req-1"
        assert result.results[1].custom_id == "req-2"


@pytest.mark.asyncio
async def test_aretrieve_batch_results_unexpected_format() -> None:
    """Test that unexpected response format produces an error item."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider
    from any_llm.types.batch import BatchResult

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")

        mock_batch_job = Mock()
        mock_batch_job.id = "batch-unexpected"
        mock_batch_job.input_files = ["file-abc"]
        mock_batch_job.endpoint = "/v1/chat/completions"
        mock_batch_job.status = Mock(value="SUCCESS")
        mock_batch_job.created_at = 1700000000
        mock_batch_job.total_requests = 1
        mock_batch_job.completed_requests = 1
        mock_batch_job.succeeded_requests = 0
        mock_batch_job.failed_requests = 0
        mock_batch_job.errors = []
        mock_batch_job.metadata = None
        mock_batch_job.output_file = "output-file-unexpected"
        mock_batch_job.error_file = None
        mock_batch_job.started_at = 1700000100
        mock_batch_job.completed_at = 1700000200

        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=mock_batch_job)

        unexpected_line = json.dumps({"custom_id": "req-3"})
        mock_response = Mock()
        mock_response.text = unexpected_line
        mocked_mistral.return_value.files.download_async = AsyncMock(return_value=mock_response)

        result = await provider._aretrieve_batch_results("batch-unexpected")

        assert isinstance(result, BatchResult)
        assert len(result.results) == 1
        assert result.results[0].custom_id == "req-3"
        assert result.results[0].error is not None
        assert result.results[0].error.code == "unknown"
        assert result.results[0].error.message == "Unexpected response format"


def _completed_batch_job() -> Mock:
    return Mock(
        id="batch-123",
        input_files=["file-in"],
        endpoint="/v1/chat/completions",
        status=Mock(value="SUCCESS"),
        created_at=1700000000,
        total_requests=2,
        completed_requests=2,
        succeeded_requests=2,
        failed_requests=0,
        errors=[],
        metadata=None,
        output_file="file-out",
        error_file=None,
        started_at=None,
        completed_at=None,
    )


def _output_line(custom_id: str, message: dict[str, Any], finish_reason: str = "stop") -> str:
    body = {
        "id": f"cmpl-{custom_id}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "magistral-medium-latest",
        "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return json.dumps({"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None})


@pytest.mark.asyncio
async def test_aretrieve_batch_results_with_reasoning_content() -> None:
    """Reasoning models return content as a list of chunks, converted as in a regular completion."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    reasoning_message = {
        "content": [
            {"type": "thinking", "thinking": [{"type": "text", "text": "2 plus 2"}], "signature": "sig"},
            {"type": "text", "text": "4"},
        ]
    }
    lines = [
        _output_line("req-text", {"content": "Paris"}),
        _output_line("req-reasoning", reasoning_message, finish_reason="model_length"),
    ]

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")
        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=_completed_batch_job())
        mocked_mistral.return_value.files.download_async = AsyncMock(return_value=Mock(text="\n".join(lines)))

        result = await provider._aretrieve_batch_results("batch-123")

    text_item, reasoning_item = result.results
    assert text_item.result is not None
    assert text_item.result.choices[0].message.content == "Paris"

    assert reasoning_item.custom_id == "req-reasoning"
    assert reasoning_item.error is None
    assert reasoning_item.result is not None
    assert reasoning_item.result.model == "magistral-medium-latest"
    choice = reasoning_item.result.choices[0]
    assert choice.finish_reason == "length"
    assert choice.message.content == "4"
    assert choice.message.reasoning is not None
    assert choice.message.reasoning.content == "2 plus 2"
    assert choice.message.extra_content == {"mistral": {"signature": "sig"}}


@pytest.mark.asyncio
async def test_aretrieve_batch_results_unparseable_body_keeps_other_results() -> None:
    """A body that cannot be parsed is reported on its own item."""
    pytest.importorskip("mistralai")
    from any_llm.providers.mistral.mistral import MistralProvider

    lines = [
        json.dumps({"custom_id": "req-bad", "response": {"status_code": 200, "body": {"id": "cmpl-bad"}}}),
        _output_line("req-good", {"content": "Paris"}),
    ]

    with patch("any_llm.providers.mistral.mistral.Mistral") as mocked_mistral:
        provider = MistralProvider(api_key="test-api-key")
        mocked_mistral.return_value.batch.jobs.get_async = AsyncMock(return_value=_completed_batch_job())
        mocked_mistral.return_value.files.download_async = AsyncMock(return_value=Mock(text="\n".join(lines)))

        result = await provider._aretrieve_batch_results("batch-123")

    bad_item, good_item = result.results
    assert bad_item.custom_id == "req-bad"
    assert bad_item.result is None
    assert bad_item.error is not None
    assert bad_item.error.code == "parse_error"
    assert good_item.result is not None
    assert good_item.result.choices[0].message.content == "Paris"
