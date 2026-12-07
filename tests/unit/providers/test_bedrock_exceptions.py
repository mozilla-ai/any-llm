# ruff: noqa: E402
from __future__ import annotations

from typing import Any

import pytest

botocore = pytest.importorskip("botocore")

from botocore.exceptions import ClientError, EventStreamError

from any_llm.exceptions import (
    AnyLLMError,
    AuthenticationError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)
from any_llm.utils.exception_handler import convert_exception


def _client_error(code: str, message: str, status: int, operation: str = "Converse") -> ClientError:
    """Build the ClientError botocore raises for an HTTP error response."""
    return ClientError(  # type: ignore[no-untyped-call]
        {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"RequestId": "req-1", "HTTPStatusCode": status, "HTTPHeaders": {}, "RetryAttempts": 0},
        },
        operation,
    )


def _event_stream_error(code: str, message: str) -> EventStreamError:
    """Build the EventStreamError botocore raises for an exception event mid-stream, which has no HTTP status."""
    return EventStreamError(  # type: ignore[no-untyped-call]
        {"Error": {"Code": code, "Message": message}}, "ConverseStream"
    )


@pytest.mark.parametrize(
    ("code", "message", "status", "expected_class"),
    [
        ("ThrottlingException", "Too many tokens, please wait before trying again.", 429, RateLimitError),
        (
            "AccessDeniedException",
            "You don't have access to the model with the specified model ID.",
            403,
            AuthenticationError,
        ),
        ("ResourceNotFoundException", "Model not found.", 404, ModelNotFoundError),
        ("ValidationException", "The provided model identifier is invalid.", 400, InvalidRequestError),
        ("ServiceUnavailableException", "Bedrock is unable to process your request.", 503, ProviderError),
        ("ModelErrorException", "The model returned an error.", 424, ProviderError),
    ],
)
def test_client_error_carries_status_and_code(
    code: str, message: str, status: int, expected_class: type[AnyLLMError]
) -> None:
    original = _client_error(code, message, status)

    result = convert_exception(original, "bedrock")

    assert type(result) is expected_class
    assert result.status_code == status
    assert result.code == code
    assert message in result.message
    assert result.original_exception is original


def test_validation_error_mentioning_throttle_stays_invalid_request() -> None:
    """Only the throttling error code marks a rate limit, not the word in a rejected parameter's name."""
    original = _client_error("ValidationException", "throttle_limit is not a supported parameter.", 400)

    result = convert_exception(original, "bedrock")

    assert type(result) is InvalidRequestError
    assert result.status_code == 400
    assert result.code == "ValidationException"


@pytest.mark.parametrize(
    ("code", "message", "expected_class"),
    [
        ("throttlingException", "Too many tokens, please wait before trying again.", RateLimitError),
        ("validationException", "Input is too long for requested model.", InvalidRequestError),
        ("modelStreamErrorException", "The model failed to generate a response.", ProviderError),
        ("internalServerException", "The request failed due to an internal error.", ProviderError),
        ("serviceUnavailableException", "Bedrock is unable to process your request.", ProviderError),
    ],
)
def test_event_stream_error_classifies_without_a_status(
    code: str, message: str, expected_class: type[AnyLLMError]
) -> None:
    original = _event_stream_error(code, message)

    result = convert_exception(original, "bedrock")

    assert type(result) is expected_class
    assert result.status_code is None
    assert result.code == code


class _ResponseDictError(Exception):
    """An exception whose ``response`` is a dict of any shape, as botocore's is."""

    def __init__(self, response: Any) -> None:
        super().__init__("boom")
        self.response = response


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"Error": "throttled", "ResponseMetadata": "429"},
        {"Error": {"Code": 429}, "ResponseMetadata": {"HTTPStatusCode": "429"}},
        {"Error": {}, "ResponseMetadata": {"HTTPStatusCode": True}},
    ],
)
def test_malformed_botocore_response_yields_no_metadata(response: dict[str, Any]) -> None:
    result = convert_exception(_ResponseDictError(response), "bedrock")

    assert result.status_code is None
    assert result.code is None
