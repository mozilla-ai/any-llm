import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai._models import construct_type
from openai.types.chat import ChatCompletionChunk as OpenAIChatCompletionChunk
from pydantic import BaseModel, ValidationError

from any_llm.exceptions import (
    AnyLLMError,
    AuthenticationError,
    ContentFilterError,
    ContextLengthExceededError,
    GatewayTimeoutError,
    InsufficientFundsError,
    InvalidRequestError,
    MissingApiKeyError,
    ModelNotFoundError,
    ProviderError,
    ProviderFileNotFoundError,
    RateLimitError,
    UpstreamProviderError,
)
from any_llm.utils.exception_handler import (
    _CLASSIFIABLE_ERRORS,
    _ERROR_PATTERNS,
    _STATUS_ERROR_CLASSES,
    _handle_exception,
    convert_exception,
    handle_exceptions,
    raise_for_error_chunk,
)


class _StatusError(Exception):
    """Provider error exposing an HTTP status directly, like openai's APIStatusError."""

    def __init__(self, status_code: int, message: str = "boom", **fields: Any) -> None:
        super().__init__(message)
        self.status_code = status_code
        for name, value in fields.items():
            setattr(self, name, value)


class _ResponseStatusError(Exception):
    """Provider error carrying the status only on an attached response object."""

    def __init__(self, status_code: int, message: str = "boom") -> None:
        super().__init__(message)

        class _Response:
            pass

        response = _Response()
        response.status_code = status_code  # type: ignore[attr-defined]
        self.response = response


class _BodyError(Exception):
    """Provider error carrying structured fields only in a response body."""

    def __init__(self, body: Any, message: str = "boom") -> None:
        super().__init__(message)
        self.body = body


def test_validation_error_bubbles_up_unchanged() -> None:
    """Test that pydantic ValidationError bubbles up unchanged.

    When using response_format with a Pydantic model, the SDK validates the response
    internally. If the LLM produces output that doesn't conform to the schema, pydantic
    raises ValidationError. This should bubble up unchanged.
    See: https://github.com/mozilla-ai/any-llm/issues/799
    """

    class Sample(BaseModel):
        value: str

    with pytest.raises(ValidationError) as exc_info:
        Sample.model_validate({"value": 123})

    original = exc_info.value

    with pytest.raises(ValidationError) as raised:
        _handle_exception(original, "openai")

    assert raised.value is original


@pytest.mark.parametrize("unified_exceptions", [False, True])
def test_not_implemented_error_bubbles_up_unchanged(unified_exceptions: bool) -> None:
    """A provider that does not implement a feature raises NotImplementedError before any request."""
    original = NotImplementedError("Provider doesn't support decide.")

    with pytest.raises(NotImplementedError) as raised:
        _handle_exception(original, "openai", unified_exceptions=unified_exceptions)

    assert raised.value is original


def test_convert_exception_insufficient_funds() -> None:
    original = Exception("Insufficient funds for this request")
    result = convert_exception(original, "gateway")
    assert isinstance(result, InsufficientFundsError)
    assert result.provider_name == "gateway"
    assert result.original_exception is original


def test_convert_exception_payment_required() -> None:
    original = Exception("Payment required")
    result = convert_exception(original, "gateway")
    assert isinstance(result, InsufficientFundsError)


def test_convert_exception_budget_exceeded() -> None:
    original = Exception("Budget exceeded for project")
    result = convert_exception(original, "gateway")
    assert isinstance(result, InsufficientFundsError)


_GEMINI_QUOTA_MESSAGE = (
    "You exceeded your current quota, please check your plan and billing details. "
    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 0, model: gemini-2.0-flash. Please retry in 42s. RESOURCE_EXHAUSTED"
)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        # OpenAI reports an exhausted quota as 429, but retrying cannot help
        # until the account is topped up, so it is not a rate limit.
        (
            _StatusError(
                429,
                "You exceeded your current quota, please check your plan and billing details.",
                body={
                    "error": {
                        "message": "You exceeded your current quota",
                        "type": "insufficient_quota",
                        "code": "insufficient_quota",
                    }
                },
            ),
            InsufficientFundsError,
        ),
        # The same code flattened onto the exception, as the OpenAI SDK exposes it.
        (_StatusError(429, "quota", code="insufficient_quota", type="insufficient_quota"), InsufficientFundsError),
        # Some OpenAI-compatible gateways report an empty balance as 429 too.
        (_StatusError(429, "Insufficient balance", code="insufficient_balance"), InsufficientFundsError),
        # Anthropic's billing type, here on a status that would otherwise win.
        (
            _StatusError(
                429, "billing", body={"type": "error", "error": {"type": "billing_error", "message": "billing"}}
            ),
            InsufficientFundsError,
        ),
        # A true rate limit keeps its class and its retry semantics.
        (
            _StatusError(
                429,
                "Rate limit reached for requests",
                body={"error": {"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"}},
            ),
            RateLimitError,
        ),
        # Gemini's quota wording is a transient rate limit, not a billing failure.
        (
            _StatusError(
                429,
                "Quota exceeded for metric: generate_content_free_tier_requests",
                body={"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
            ),
            RateLimitError,
        ),
        # 402 stays insufficient funds with or without a structured code.
        (_StatusError(402, "Insufficient balance", code="insufficient_balance"), InsufficientFundsError),
        (_StatusError(402, "Payment required"), InsufficientFundsError),
        # No status and no code: the billing wording alone still classifies.
        (
            Exception("You exceeded your current quota, please check your plan and billing details."),
            InsufficientFundsError,
        ),
        (Exception("insufficient_quota"), InsufficientFundsError),
        (Exception("Quota exceeded for metric: requests per minute"), RateLimitError),
        # Gemini's full quota message opens with the billing wording above, but
        # its per-metric line and RESOURCE_EXHAUSTED marker make it a transient
        # rate limit. Mid-stream the attached response still says 200, and a
        # flattened error may carry no status at all; both must stay retryable.
        (_ResponseStatusError(200, _GEMINI_QUOTA_MESSAGE), RateLimitError),
        (Exception(_GEMINI_QUOTA_MESSAGE), RateLimitError),
        # A structured billing code still wins over the Gemini markers.
        (_StatusError(429, _GEMINI_QUOTA_MESSAGE, code="insufficient_quota"), InsufficientFundsError),
        # Billing codes match only as complete tokens, so a parameter or code
        # that merely contains one keeps its own class.
        (
            _StatusError(400, "Invalid value for billing_error_handler: expected a boolean"),
            InvalidRequestError,
        ),
        (_ResponseStatusError(200, "billing_error_handler_failed"), ProviderError),
    ],
)
def test_convert_exception_billing_codes_beat_the_status(error: Exception, expected: type[AnyLLMError]) -> None:
    result = convert_exception(error, "openai")
    assert type(result) is expected


def test_convert_exception_bad_gateway() -> None:
    original = Exception("Bad gateway")
    result = convert_exception(original, "gateway")
    assert isinstance(result, UpstreamProviderError)
    assert result.provider_name == "gateway"
    assert result.original_exception is original


def test_convert_exception_upstream_provider_error() -> None:
    original = Exception("Upstream provider error")
    result = convert_exception(original, "gateway")
    assert isinstance(result, UpstreamProviderError)


def test_convert_exception_gateway_timeout() -> None:
    original = Exception("Gateway timeout")
    result = convert_exception(original, "gateway")
    assert isinstance(result, GatewayTimeoutError)
    assert result.provider_name == "gateway"
    assert result.original_exception is original


def test_convert_exception_api_key_is_invalid() -> None:
    """Test that 'Your API key is invalid' is classified as AuthenticationError.

    When a provider returns a message like 'Your API key is invalid', the word
    'invalid' appears after 'api key' with intervening words. The auth regex must
    catch this before the broad 'invalid' pattern misclassifies it as InvalidRequestError.
    """
    from any_llm.exceptions import AuthenticationError, InvalidRequestError

    original = Exception("Your API key is invalid")
    result = convert_exception(original, "openai")
    assert isinstance(result, AuthenticationError)
    assert not isinstance(result, InvalidRequestError)


def test_convert_exception_api_key_not_valid_with_intervening_words() -> None:
    """Test that variations with words between 'api key' and 'invalid' are caught."""
    from any_llm.exceptions import AuthenticationError

    original = Exception("The provided api key seems invalid for this request")
    result = convert_exception(original, "openai")
    assert isinstance(result, AuthenticationError)


def test_convert_exception_invalid_api_key_word_boundary() -> None:
    """Test that 'invalid' near 'api key' is treated as auth error, not invalid request."""
    from any_llm.exceptions import AuthenticationError

    original = Exception("Invalid API key provided")
    result = convert_exception(original, "openai")
    assert isinstance(result, AuthenticationError)


def test_any_llm_error_metadata_defaults_to_none() -> None:
    """An exception constructed without metadata still exposes the fields."""
    error = AnyLLMError("something failed")
    assert error.status_code is None
    assert error.code is None
    assert error.param is None
    assert error.error_type is None


def test_convert_exception_carries_status_code_from_attribute() -> None:
    result = convert_exception(_StatusError(400, "Invalid request"), "openai")
    assert isinstance(result, InvalidRequestError)
    assert result.status_code == 400


def test_convert_exception_carries_status_code_from_response() -> None:
    """A status carried only on the attached response is still recovered."""
    result = convert_exception(_ResponseStatusError(400, "Invalid request"), "openai")
    assert result.status_code == 400


def test_convert_exception_carries_status_from_aiohttp_style_response() -> None:
    """aiohttp responses spell it ``status``, which google-genai attaches on its async path."""
    error = _ResponseStatusError(400, "Invalid request")
    del error.response.status_code  # type: ignore[attr-defined]
    error.response.status = 400  # type: ignore[attr-defined]
    assert convert_exception(error, "openai").status_code == 400


def test_convert_exception_prefers_status_code_attribute_over_response() -> None:
    error = _ResponseStatusError(500, "Invalid request")
    error.status_code = 400  # type: ignore[attr-defined]
    assert convert_exception(error, "openai").status_code == 400


def test_convert_exception_ignores_non_integer_status_code() -> None:
    """A provider that stores something other than an int is treated as absent."""
    result = convert_exception(_StatusError("400", "Invalid request"), "openai")  # type: ignore[arg-type]
    assert result.status_code is None


def test_convert_exception_ignores_response_without_usable_status() -> None:
    """An attached response that reports no integer status yields no status_code."""
    error = _ResponseStatusError(400, "Invalid request")
    error.response.status_code = None  # type: ignore[attr-defined]
    assert convert_exception(error, "openai").status_code is None


def test_convert_exception_carries_param_code_and_type_from_attributes() -> None:
    """The OpenAI SDK populates these directly, so they are read off the exception."""
    error = _StatusError(
        400,
        "Invalid request",
        param="reasoning_effort",
        code="unsupported_parameter",
        type="invalid_request_error",
    )
    result = convert_exception(error, "openai")
    assert result.param == "reasoning_effort"
    assert result.code == "unsupported_parameter"
    assert result.error_type == "invalid_request_error"


def test_convert_exception_reads_metadata_from_flat_body() -> None:
    error = _BodyError(
        {"param": "reasoning_effort", "code": "unsupported_parameter", "type": "invalid_request_error"},
        "Invalid request",
    )
    result = convert_exception(error, "openai")
    assert result.param == "reasoning_effort"
    assert result.code == "unsupported_parameter"
    assert result.error_type == "invalid_request_error"


def test_convert_exception_reads_metadata_from_nested_error_body() -> None:
    """Bodies that keep the ``{"error": {...}}`` nesting are unwrapped."""
    error = _BodyError(
        {"error": {"param": "reasoning_effort", "code": "unsupported_parameter", "type": "invalid_request_error"}},
        "Invalid request",
    )
    result = convert_exception(error, "openai")
    assert result.param == "reasoning_effort"
    assert result.code == "unsupported_parameter"
    assert result.error_type == "invalid_request_error"


def test_convert_exception_prefers_attribute_over_body() -> None:
    error = _BodyError({"param": "from_body"}, "Invalid request")
    error.param = "from_attribute"  # type: ignore[attr-defined]
    assert convert_exception(error, "openai").param == "from_attribute"


def test_convert_exception_prefers_nested_error_detail_over_envelope() -> None:
    """When a body nests an ``error`` dict, that detail wins over the envelope."""
    error = _BodyError({"param": "envelope", "error": {"param": "detail"}}, "Invalid request")
    assert convert_exception(error, "openai").param == "detail"


def test_convert_exception_ignores_anthropic_envelope_type() -> None:
    """Anthropic's envelope carries a literal ``"type": "error"`` alongside the
    real category in the nested dict; the nested value must win."""
    error = _BodyError(
        {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid request"}},
        "Invalid request",
    )
    assert convert_exception(error, "openai").error_type == "invalid_request_error"


@pytest.mark.parametrize("body", [None, "not a dict", 42, ["param"], {"error": "not a dict"}])
def test_convert_exception_tolerates_unusable_body(body: Any) -> None:
    """A body that is not a dict (or whose ``error`` is not a dict) yields no metadata."""
    result = convert_exception(_BodyError(body, "Invalid request"), "openai")
    assert result.param is None
    assert result.code is None
    assert result.error_type is None


def test_convert_exception_ignores_non_string_body_values() -> None:
    """OpenAI sends ``'code': None`` on some errors; non-strings are treated as absent."""
    error = _BodyError({"param": None, "code": 500, "type": ["invalid"]}, "Invalid request")
    result = convert_exception(error, "openai")
    assert result.param is None
    assert result.code is None
    assert result.error_type is None


def test_convert_exception_leaves_metadata_none_for_non_http_failure() -> None:
    """A timeout carries no HTTP status, so every structured field stays None."""
    result = convert_exception(TimeoutError("request timed out"), "openai")
    assert isinstance(result, ProviderError)
    assert result.status_code is None
    assert result.code is None
    assert result.param is None
    assert result.error_type is None


def test_convert_exception_carries_retry_after_from_response_headers() -> None:
    """RateLimitError.retry_after is filled from the Retry-After header."""
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {"retry-after": "30"}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == "30"


def test_convert_exception_reads_retry_after_case_insensitively() -> None:
    """A plain dict is case-sensitive, so the canonical header spelling is tried too."""
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == "Wed, 21 Oct 2026 07:28:00 GMT"


def test_convert_exception_stringifies_numeric_retry_after() -> None:
    """A header store holding an int still yields the declared str type."""
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {"retry-after": 30}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == "30"


class _StatusHeadersError(Exception):
    """An SDK error that keeps the status and headers on itself, as typesafe-sdk does."""

    def __init__(self, status: int, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.headers = headers or {}


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (402, InsufficientFundsError),
        (422, InvalidRequestError),
        (502, UpstreamProviderError),
        (504, GatewayTimeoutError),
    ],
)
def test_convert_exception_reads_status_off_the_exception(status: int, expected: type[AnyLLMError]) -> None:
    result = convert_exception(_StatusHeadersError(status, "status code (no body)"), "typesafe")
    assert type(result) is expected
    assert result.status_code == status


def test_convert_exception_reads_retry_after_off_the_exception() -> None:
    error = _StatusHeadersError(429, "slow down", {"retry-after": "7"})
    result = convert_exception(error, "typesafe")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == "7"


def test_convert_exception_falls_back_to_response_retry_after() -> None:
    """Headers on the exception that lack Retry-After must not hide the response's."""
    error = _StatusHeadersError(429, "slow down", {"x-request-id": "abc"})
    error.response = MagicMock(headers={"retry-after": "9"})  # type: ignore[attr-defined]
    result = convert_exception(error, "typesafe")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == "9"


@pytest.mark.parametrize("host", ["http://safety-api.acme.internal", "https://auth-proxy.local:8080"])
def test_convert_exception_ignores_urls_in_the_message(host: str) -> None:
    """A hostname in the endpoint prefix must not pick the class over the status."""
    error = _StatusHeadersError(400, f"POST {host}/v1/systemone: 400 bad question")
    result = convert_exception(error, "typesafe")
    assert type(result) is InvalidRequestError


def test_convert_exception_retry_after_is_none_without_the_header() -> None:
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after is None


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after-ms": "1500"}, "1.5"),
        ({"Retry-After-Ms": "2000"}, "2"),
        ({"retry-after-ms": 250}, "0.25"),
        ({"retry-after-ms": "0"}, "0"),
        ({"retry-after-ms": "1500", "retry-after": "30"}, "30"),
    ],
)
def test_convert_exception_falls_back_to_retry_after_ms(headers: dict[str, object], expected: str) -> None:
    """retry-after-ms becomes seconds, but only when retry-after is absent."""
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = headers  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == expected


def test_convert_exception_prefers_retry_after_from_the_response_over_ms_on_the_exception() -> None:
    error = _StatusHeadersError(429, "slow down", {"retry-after-ms": "1500"})
    error.response = MagicMock(headers={"retry-after": "9"})  # type: ignore[attr-defined]
    result = convert_exception(error, "typesafe")
    assert isinstance(result, RateLimitError)
    assert result.retry_after == "9"


@pytest.mark.parametrize(
    "value", ["soon", "-5", "nan", "inf", "", "1e1000000", "1e999999", "1e-999999", True, 1.5, object()]
)
def test_convert_exception_rejects_unusable_retry_after_ms_values(value: object) -> None:
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {"retry-after-ms": value}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after is None


@pytest.mark.parametrize(
    "details",
    [None, "quota exceeded", {"error": "quota exceeded"}, {"error": {"details": "RetryInfo"}}, {"error": {}}],
    ids=["none", "string-body", "string-error", "string-details", "no-details"],
)
def test_convert_exception_ignores_a_details_body_without_retry_info(details: object) -> None:
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {}  # type: ignore[attr-defined]
    error.details = details  # type: ignore[attr-defined]
    result = convert_exception(error, "gemini")
    assert isinstance(result, RateLimitError)
    assert result.retry_after is None


@pytest.mark.parametrize("value", [True, 30.5, object()])
def test_convert_exception_rejects_unusable_retry_after_values(value: object) -> None:
    """Only a string or a plain int is a usable retry hint.

    bool is excluded deliberately even though it is an int subclass: ``True``
    would stringify to ``"True"``, which is not a delay a caller can act on.
    """
    error = _ResponseStatusError(429, "Rate limit exceeded")
    error.response.headers = {"retry-after": value}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after is None


def test_convert_exception_retry_after_is_none_without_usable_headers() -> None:
    """A response with no headers mapping at all does not raise."""
    error = _ResponseStatusError(429, "Rate limit exceeded")
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.retry_after is None


def test_convert_exception_ignores_retry_after_on_non_rate_limit_errors() -> None:
    """Only RateLimitError declares retry_after, so nothing else grows the field."""
    error = _ResponseStatusError(400, "Invalid request")
    error.response.headers = {"retry-after": "30"}  # type: ignore[attr-defined]
    result = convert_exception(error, "openai")
    assert isinstance(result, InvalidRequestError)
    assert not hasattr(result, "retry_after")


def test_convert_exception_carries_metadata_onto_rate_limit_error() -> None:
    """RateLimitError overrides ``__init__``, so it must forward the new fields."""
    error = _StatusError(429, "Rate limit exceeded", code="rate_limit_exceeded", type="rate_limit_error")
    result = convert_exception(error, "openai")
    assert isinstance(result, RateLimitError)
    assert result.status_code == 429
    assert result.code == "rate_limit_exceeded"
    assert result.error_type == "rate_limit_error"
    assert result.retry_after is None


def test_convert_exception_preserves_already_unified_error_untouched() -> None:
    """An AnyLLMError passes through with the metadata it was built with."""
    original = InvalidRequestError("Invalid request", status_code=400, param="reasoning_effort")
    result = convert_exception(original, "openai")
    assert result is original
    assert result.status_code == 400
    assert result.param == "reasoning_effort"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Rate limit exceeded", RateLimitError),
        ("Unauthorized", AuthenticationError),
        ("This model's maximum context length is 8192 tokens", ContextLengthExceededError),
        ("The model gpt-9 does not exist", ModelNotFoundError),
        ("Your request was blocked by the content policy", ContentFilterError),
        ("Invalid value for temperature", InvalidRequestError),
        ("Payment required", InsufficientFundsError),
        ("Bad gateway", UpstreamProviderError),
        ("Gateway timeout", GatewayTimeoutError),
        ("Connection reset by peer", ProviderError),
        ("Wibble wobble", ProviderError),
    ],
)
def test_convert_exception_classification_order_is_pinned(message: str, expected: type[AnyLLMError]) -> None:
    """One representative message per entry in the ordered pattern table.

    The table is matched first-hit-wins, so a reordering or a broadened pattern
    silently re-routes failures to a different exception type. Pinning every
    entry (including the unmatched fallback) makes that visible.
    """
    assert type(convert_exception(Exception(message), "openai")) is expected


@pytest.mark.parametrize(
    "message",
    [
        "AsyncCompletions.create() got an unexpected keyword argument 'not_a_param'",
        "AsyncCompletions.create() got an unexpected keyword argument 'safety_settings'",
        "AsyncCompletions.create() got an unexpected keyword argument 'auth_token'",
        "create() got multiple values for argument 'model'",
        "create() got multiple values for keyword argument 'model'",
        "create() missing 1 required positional argument: 'model'",
        "create() missing 2 required keyword-only arguments: 'model' and 'messages'",
        "create() takes 2 positional arguments but 3 were given",
        "create() takes from 1 to 2 positional arguments but 3 were given",
    ],
)
def test_local_call_signature_mistakes_are_invalid_requests(message: str) -> None:
    """A TypeError raised before anything is sent is the caller's mistake, not a provider fault."""
    assert type(convert_exception(TypeError(message), "openai")) is InvalidRequestError


def test_malformed_response_value_error_is_still_a_provider_error() -> None:
    """A type-based rule would misfile this; only the interpreter's wording marks a signature mistake."""
    error = ValueError("Expecting value: line 1 column 1 (char 0)")
    assert type(convert_exception(error, "openai")) is ProviderError


@pytest.mark.parametrize(
    ("sdk_module", "http_module"),
    [
        ("openai", "httpx2"),
        ("anthropic", "httpx2"),
        ("groq", "httpx"),
        ("together", "httpx"),
        ("cerebras.cloud.sdk", "httpx"),
    ],
)
def test_sdk_response_validation_error_is_a_provider_error(sdk_module: str, http_module: str) -> None:
    """A 200 body the SDK cannot parse is a provider fault, though the SDK's message says "invalid"."""
    sdk = pytest.importorskip(sdk_module)
    http = pytest.importorskip(http_module)
    response = http.Response(200, request=http.Request("POST", "https://example.test/v1/chat/completions"))
    original = sdk.APIResponseValidationError(response=response, body={})

    result = convert_exception(original, sdk_module)

    assert type(result) is ProviderError
    assert result.status_code == 200
    assert result.original_exception is original


def test_every_classified_class_accepts_the_metadata_keywords() -> None:
    """Every class the tables or a provider can select must accept the structured metadata keywords.

    convert_exception constructs through a ``type[AnyLLMError]`` variable, so
    mypy checks the call against the base signature only. A subclass with an
    incompatible ``__init__`` (MissingApiKeyError, BatchNotCompleteError) would
    pass the type check and raise TypeError inside the exception handler,
    masking the provider's original error. Both tables and a provider's pick
    feed that construction site, and the set covers all of them.
    """
    assert {error_class for _pattern, error_class in _ERROR_PATTERNS} <= _CLASSIFIABLE_ERRORS
    assert set(_STATUS_ERROR_CLASSES.values()) <= _CLASSIFIABLE_ERRORS
    for error_class in _CLASSIFIABLE_ERRORS:
        error = error_class(
            message="boom",
            original_exception=ValueError("boom"),
            provider_name="openai",
            status_code=400,
            code="unsupported_parameter",
            param="reasoning_effort",
            error_type="invalid_request_error",
        )
        assert error.status_code == 400
        assert error.code == "unsupported_parameter"
        assert error.param == "reasoning_effort"
        assert error.error_type == "invalid_request_error"


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (401, AuthenticationError),
        (402, InsufficientFundsError),
        (403, AuthenticationError),
        (404, ModelNotFoundError),
        (429, RateLimitError),
        (502, UpstreamProviderError),
        (504, GatewayTimeoutError),
    ],
)
def test_unambiguous_status_wins_over_an_unhelpful_message(status_code: int, expected: type[AnyLLMError]) -> None:
    """A provider that returns a generic body still classifies from its status.

    Before, "Something went wrong" matched no pattern and fell through to
    ProviderError regardless of the status, so a 429 or a 401 was indistinguishable
    from an outage.
    """
    assert type(convert_exception(_StatusError(status_code, "Something went wrong"), "openai")) is expected


@pytest.mark.parametrize("status_code", [401, 402, 404, 429, 502, 504])
def test_unambiguous_status_wins_over_a_contradicting_message(status_code: int) -> None:
    """The status is what the provider sent; a message coincidence cannot override it."""
    error = _StatusError(status_code, "The response was filtered due to the content policy")
    assert not isinstance(convert_exception(error, "openai"), ContentFilterError)


@pytest.mark.parametrize("status_code", [500, 503, 529])
def test_server_errors_are_provider_errors_regardless_of_message(status_code: int) -> None:
    """The misclassification called out in #1190: a 5xx whose body mentions
    "policy" is a provider fault, not a content-filter rejection."""
    error = _StatusError(status_code, "Internal error while applying the content policy")
    assert type(convert_exception(error, "openai")) is ProviderError


@pytest.mark.parametrize("status_code", [400, 422])
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("This model's maximum context length is 8192 tokens", ContextLengthExceededError),
        ("The response was filtered due to the content policy", ContentFilterError),
        ("Incorrect API key provided", AuthenticationError),
        ("The model gpt-9 does not exist", ModelNotFoundError),
        ("Budget exceeded for this project", InsufficientFundsError),
    ],
)
def test_rejected_request_keeps_the_specific_cause_from_the_message(
    status_code: int, message: str, expected: type[AnyLLMError]
) -> None:
    """400/422 says the request was rejected but not why.

    ContextLengthExceededError and ContentFilterError have no status of their own
    (OpenAI returns 400 for both) and some providers report a bad key as a 400, so
    the patterns still decide here. Keying 400 straight to InvalidRequestError would
    make those classes unreachable for any provider that reports a status.
    """
    assert type(convert_exception(_StatusError(status_code, message), "openai")) is expected


@pytest.mark.parametrize("status_code", [400, 422])
def test_rejected_request_falls_back_to_invalid_request(status_code: int) -> None:
    """With no specific cause in the message, a rejected request is the caller's
    problem, so it lands on InvalidRequestError rather than ProviderError."""
    error = _StatusError(status_code, "Something went wrong")
    assert type(convert_exception(error, "openai")) is InvalidRequestError


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        (
            "anthropic",
            (
                "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
                "'message': 'prompt is too long: 208310 tokens > 200000 maximum'}}"
            ),
        ),
        (
            "gemini",
            (
                "400 INVALID_ARGUMENT. {'error': {'code': 400, 'message': 'The input token count (1200000) "
                "exceeds the maximum number of tokens allowed (1048576).', 'status': 'INVALID_ARGUMENT'}}"
            ),
        ),
    ],
)
def test_provider_context_window_overflow_is_context_length_exceeded(provider: str, message: str) -> None:
    """Anthropic and Gemini word a context-window overflow without "context length",
    and their 400 bodies also mention "invalid", which the broader pattern would claim."""
    assert type(convert_exception(_StatusError(400, message), provider)) is ContextLengthExceededError


def test_output_token_limit_is_not_context_length_exceeded() -> None:
    """Anthropic's max_tokens rejection also names a token maximum, but it is a bad
    parameter, not an oversized prompt."""
    message = (
        "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
        "'message': 'max_tokens: 100000 > 64000, which is the maximum allowed number of output tokens "
        "for claude-sonnet-4-5-20250929'}}"
    )
    assert type(convert_exception(_StatusError(400, message), "anthropic")) is InvalidRequestError


@pytest.mark.parametrize("status_code", [409, 413, 418, 302])
def test_unmapped_status_defers_to_the_message_patterns(status_code: int) -> None:
    """A status with no agreed meaning here leaves the patterns in charge."""
    error = _StatusError(status_code, "This model's maximum context length is 8192 tokens")
    assert type(convert_exception(error, "openai")) is ContextLengthExceededError


def test_status_free_failures_still_use_the_message_patterns() -> None:
    """The status-free path is unchanged, so a timeout or an SDK error carrying no
    status classifies exactly as it did before."""
    assert type(convert_exception(Exception("Rate limit reached"), "openai")) is RateLimitError
    assert type(convert_exception(TimeoutError("request timed out"), "openai")) is ProviderError


_STREAM_ERROR = "stream broke"
_CLOSE_ERROR = "close broke"


class _SdkStream:
    """An SDK stream like openai's AsyncStream: iterable, closed through an async close(), no aclose()."""

    def __init__(self, *, hang: bool = False, close_error: Exception | None = None) -> None:
        """Optionally hang after the first item, and optionally fail on close()."""
        self.hang = hang
        self.hanging = asyncio.Event()
        self.close_error = close_error
        self.close_calls = 0

    async def __aiter__(self) -> AsyncIterator[int]:
        """Yield 0, 1, 2, parking after 0 when asked to hang."""
        yield 0
        if self.hang:
            self.hanging.set()
            await asyncio.Event().wait()
        yield 1
        yield 2

    async def close(self) -> None:
        """Count the call, then raise the configured error if any."""
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _SyncCloseStream:
    """A stream that fails after its first item and spells its close synchronously."""

    def __init__(self, *, close_error: Exception | None = None) -> None:
        """Optionally fail on close()."""
        self.close_error = close_error
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[int]:
        """Yield one item, then fail."""
        yield 1
        raise ProviderError(_STREAM_ERROR)

    def close(self) -> None:
        """Mark closed, then raise the configured error if any."""
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class _PlainIterable:
    """An async iterable with neither aclose() nor close()."""

    async def __aiter__(self) -> AsyncIterator[int]:
        """Yield 1, 2."""
        yield 1
        yield 2


class _Provider:
    """A provider whose stream() hands back whatever source it is given, wrapped by handle_exceptions."""

    PROVIDER_NAME = "test"

    @handle_exceptions(wrap_streaming=True)
    async def stream(self, source: Any) -> Any:
        """Return the source stream; the decorator wraps it."""
        return source


async def _wrapped(source: Any) -> Any:
    """The source as callers receive it: inside _wrap_async_iterator."""
    return await _Provider().stream(source)


@pytest.mark.asyncio
async def test_closing_the_wrapped_stream_closes_the_provider_stream() -> None:
    """A caller's aclose() reaches the provider stream, whether it spells it aclose or close, exactly once."""
    closed: list[str] = []

    async def generate() -> AsyncIterator[int]:
        """Record when the generator is closed."""
        try:
            yield 0
            yield 1
        finally:
            closed.append("generator")

    wrapped = await _wrapped(generate())
    await wrapped.__anext__()
    await wrapped.aclose()
    assert closed == ["generator"]

    sdk_stream = _SdkStream()
    wrapped = await _wrapped(sdk_stream)
    await wrapped.__anext__()
    await wrapped.aclose()
    await wrapped.aclose()
    assert sdk_stream.close_calls == 1


@pytest.mark.asyncio
async def test_closing_before_the_first_read_closes_the_provider_stream() -> None:
    """aclose() on a stream nothing has read still reaches the SDK stream."""
    sdk_stream = _SdkStream()
    wrapped = await _wrapped(sdk_stream)
    await wrapped.aclose()
    assert sdk_stream.close_calls == 1


@pytest.mark.asyncio
async def test_provider_stream_closes_after_exhaustion() -> None:
    """Reading a stream to the end closes the SDK stream beneath it."""
    sdk_stream = _SdkStream()
    assert [item async for item in await _wrapped(sdk_stream)] == [0, 1, 2]
    assert sdk_stream.close_calls == 1


@pytest.mark.asyncio
async def test_provider_stream_closes_when_the_consumer_is_cancelled() -> None:
    """Cancellation lands inside the provider stream; the wrapper still closes it on the way out."""
    sdk_stream = _SdkStream(hang=True)
    wrapped = await _wrapped(sdk_stream)

    async def consume() -> None:
        """Iterate until cancelled."""
        async for _ in wrapped:
            pass

    task = asyncio.create_task(consume())
    await sdk_stream.hanging.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sdk_stream.close_calls == 1


@pytest.mark.asyncio
async def test_iteration_error_surfaces_after_a_sync_close() -> None:
    """The failing stream is still closed, without awaiting its sync close(), and its error is what the caller sees."""
    stream = _SyncCloseStream()
    with pytest.raises(ProviderError, match=_STREAM_ERROR):
        async for _ in await _wrapped(stream):
            pass
    assert stream.closed


@pytest.mark.asyncio
async def test_a_failing_close_never_outranks_the_stream_outcome() -> None:
    """A close() that raises changes nothing: the stream's own error wins, and a clean run stays clean."""
    with pytest.raises(ProviderError, match=_STREAM_ERROR):
        async for _ in await _wrapped(_SyncCloseStream(close_error=RuntimeError(_CLOSE_ERROR))):
            pass

    sdk_stream = _SdkStream(close_error=RuntimeError(_CLOSE_ERROR))
    assert [item async for item in await _wrapped(sdk_stream)] == [0, 1, 2]
    assert sdk_stream.close_calls == 1


@pytest.mark.asyncio
async def test_iterator_without_a_close_method_is_left_alone() -> None:
    """A source with neither aclose() nor close() streams through untouched."""
    assert [item async for item in await _wrapped(_PlainIterable())] == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("consume_first", [False, True])
async def test_closed_wrapper_never_resumes_source(consume_first: bool) -> None:
    source = _SdkStream()
    wrapped = await _wrapped(source)
    if consume_first:
        await anext(wrapped)
    await wrapped.aclose()
    with pytest.raises(StopAsyncIteration):
        await anext(wrapped)
    assert source.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unified", [False, True])
async def test_iterator_startup_failure_is_handled_and_closed(unified: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANY_LLM_UNIFIED_EXCEPTIONS", "1" if unified else "0")
    error = _StatusError(429, "rate limit exceeded")
    source = MagicMock(spec=["__aiter__", "close"])
    source.__aiter__.side_effect = error
    source.close = AsyncMock()
    wrapped = await _wrapped(source)
    source.__aiter__.assert_not_called()

    if unified:
        with pytest.raises(RateLimitError) as caught:
            await anext(wrapped)
        assert caught.value.original_exception is error
    else:
        with (
            pytest.warns(DeprecationWarning, match="Provider-specific exceptions"),
            pytest.raises(_StatusError) as original,
        ):
            await anext(wrapped)
        assert original.value is error

    with pytest.raises(StopAsyncIteration):
        await anext(wrapped)
    source.__aiter__.assert_called_once()
    source.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_before_read_does_not_initialize_iterator() -> None:
    source = MagicMock(spec=["__aiter__", "close"])
    source.__aiter__.side_effect = AssertionError("must not initialize a closed stream")
    source.close = AsyncMock()
    wrapped = await _wrapped(source)
    await wrapped.aclose()
    with pytest.raises(StopAsyncIteration):
        await anext(wrapped)
    source.__aiter__.assert_not_called()
    source.close.assert_awaited_once()


def test_convert_exception_ignores_a_boolean_status_code() -> None:
    """bool subclasses int, so True must not be read as HTTP status 1."""
    original = _StatusError(True, "Invalid request")
    result = convert_exception(original, "gateway")
    assert result.status_code is None


def test_convert_exception_ignores_a_boolean_response_status() -> None:
    original = Exception("Invalid request")
    original.response = type("Response", (), {"status_code": True, "status": False})()  # type: ignore[attr-defined]
    result = convert_exception(original, "gateway")
    assert result.status_code is None


def test_convert_exception_uses_the_class_a_provider_picks() -> None:
    original = _StatusError(200, "Invalid response data at 'answers'.", headers={"retry-after": "3"})

    result = convert_exception(original, "typesafe", classify=lambda _exc: RateLimitError)

    assert type(result) is RateLimitError
    assert result.status_code == 200
    assert result.retry_after == "3"
    assert result.original_exception is original


def test_convert_exception_falls_back_when_the_provider_defers() -> None:
    classify = MagicMock(return_value=None)
    original = Exception("At least one question is required.")

    result = convert_exception(original, "typesafe", classify=classify)

    assert type(result) is ProviderError
    classify.assert_called_once_with(original)


class _ClassifyingProvider(_Provider):
    """A provider that reports every failure as a caller mistake."""

    _unified_exceptions = True

    @staticmethod
    def _classify_exception(exception: Exception) -> type[AnyLLMError] | None:
        return InvalidRequestError

    @handle_exceptions()
    async def call(self, error: Exception) -> None:
        raise error

    @handle_exceptions(wrap_streaming=True)
    async def fail_before_streaming(self, error: Exception) -> Any:
        raise error


@pytest.mark.asyncio
async def test_handle_exceptions_asks_the_provider_to_classify() -> None:
    provider = _ClassifyingProvider()
    original = TimeoutError("request timed out")

    async def failing_stream() -> AsyncIterator[int]:
        raise original
        yield  # pragma: no cover

    with pytest.raises(InvalidRequestError) as call_error:
        await provider.call(original)
    with pytest.raises(InvalidRequestError) as startup_error:
        await provider.fail_before_streaming(original)
    with pytest.raises(InvalidRequestError) as stream_error:
        await anext(await provider.stream(failing_stream()))

    for caught in (call_error, startup_error, stream_error):
        assert caught.value.original_exception is original


def _raise_key_error(_exception: Exception) -> type[AnyLLMError] | None:
    key = "detail"
    raise KeyError(key)


@pytest.mark.parametrize(
    "classify",
    [
        _raise_key_error,
        lambda _exc: MissingApiKeyError,
        lambda _exc: MagicMock(),
        lambda _exc: [],
    ],
    ids=["raises", "rejects-metadata-keywords", "mock", "unhashable"],
)
def test_convert_exception_ignores_an_unusable_provider_pick(classify: Any) -> None:
    result = convert_exception(_StatusError(429, "slow down"), "test", classify=classify)

    assert type(result) is RateLimitError


def test_file_operation_keeps_the_provider_pick_for_a_404() -> None:
    original = _StatusError(404, "No such file")

    with pytest.raises(InvalidRequestError) as picked:
        _handle_exception(
            original, "test", file_operation=True, unified_exceptions=True, classify=lambda _exc: InvalidRequestError
        )
    with pytest.raises(ProviderFileNotFoundError):
        _handle_exception(original, "test", file_operation=True, unified_exceptions=True, classify=lambda _exc: None)

    assert type(picked.value) is InvalidRequestError


def test_handle_exception_skips_the_provider_without_unified_exceptions() -> None:
    classify = MagicMock(return_value=InvalidRequestError)
    original = TimeoutError("request timed out")

    with (
        pytest.warns(DeprecationWarning, match="Provider-specific exceptions"),
        pytest.raises(TimeoutError),
    ):
        _handle_exception(original, "test", unified_exceptions=False, classify=classify)

    classify.assert_not_called()


def test_handle_exception_names_the_provider_on_an_unnamed_any_llm_error() -> None:
    """An AnyLLMError raised by any-llm's own conversion code gets the provider's name."""
    original = ProviderError("boom")

    with pytest.raises(ProviderError) as raised:
        _handle_exception(original, "fireworks")

    assert raised.value is original
    assert raised.value.provider_name == "fireworks"


def test_handle_exception_keeps_the_provider_name_an_any_llm_error_already_has() -> None:
    original = ProviderError("boom", provider_name="openai")

    with pytest.raises(ProviderError):
        _handle_exception(original, "openrouter")

    assert original.provider_name == "openai"


@pytest.mark.parametrize(
    ("chunk", "expected_class", "status_code", "code", "error_type"),
    [
        (
            {"error": {"message": "Engine overloaded", "type": "internal_server_error", "code": "internal_error"}},
            ProviderError,
            None,
            "internal_error",
            "internal_server_error",
        ),
        ({"error": {"message": "Slow down", "code": 429}}, RateLimitError, 429, None, None),
        (
            {
                "error": {
                    "message": "You exceeded your current quota",
                    "type": "insufficient_quota",
                    "code": "insufficient_quota",
                    "status_code": 429,
                }
            },
            InsufficientFundsError,
            429,
            "insufficient_quota",
            "insufficient_quota",
        ),
        ({"error": {"message": "Upstream failed", "code": 502}}, UpstreamProviderError, 502, None, None),
        (
            {"error": {"message": "Too many requests", "type": "rate_limit_error"}},
            RateLimitError,
            None,
            None,
            "rate_limit_error",
        ),
        (
            {"object": "error", "message": "bad max_tokens", "type": "BadRequestError", "code": 400},
            InvalidRequestError,
            400,
            None,
            "BadRequestError",
        ),
        ({"error": {"message": "Overloaded", "status": 503}}, ProviderError, 503, None, None),
    ],
)
def test_raise_for_error_chunk_classifies_the_payload(
    chunk: dict[str, Any],
    expected_class: type[AnyLLMError],
    status_code: int | None,
    code: str | None,
    error_type: str | None,
) -> None:
    with pytest.raises(AnyLLMError) as raised:
        raise_for_error_chunk(chunk)

    assert type(raised.value) is expected_class
    assert raised.value.status_code == status_code
    assert raised.value.code == code
    assert raised.value.error_type == error_type
    assert raised.value.provider_name is None


def test_raise_for_error_chunk_reads_a_string_error() -> None:
    with pytest.raises(ProviderError, match=r"^Something went wrong$"):
        raise_for_error_chunk({"error": "Something went wrong"})


def test_raise_for_error_chunk_falls_back_to_a_default_message() -> None:
    with pytest.raises(ProviderError) as raised:
        raise_for_error_chunk({"error": {"code": "server_error", "message": ""}})

    assert raised.value.message == "The provider reported an error during streaming"
    assert raised.value.code == "server_error"


def test_raise_for_error_chunk_treats_an_empty_error_mapping_as_an_error() -> None:
    with pytest.raises(ProviderError) as raised:
        raise_for_error_chunk({"error": {}})

    assert raised.value.message == "The provider reported an error during streaming"
    assert raised.value.status_code is None


def test_raise_for_error_chunk_ignores_a_status_outside_the_error_range() -> None:
    with pytest.raises(ProviderError) as raised:
        raise_for_error_chunk({"error": {"message": "boom", "code": 200, "status": True}})

    assert raised.value.status_code is None


def test_raise_for_error_chunk_reads_an_sdk_model() -> None:
    """The OpenAI SDK builds a chunk from any JSON object, keeping unknown fields as attributes."""
    chunk = construct_type(
        type_=OpenAIChatCompletionChunk, value={"object": "error", "message": "boom", "type": "server_error"}
    )

    with pytest.raises(ProviderError, match=r"^boom$"):
        raise_for_error_chunk(chunk)


@pytest.mark.parametrize(
    "chunk",
    [
        {"id": "c", "object": "chat.completion.chunk", "choices": [], "error": None},
        {"id": "c", "object": "chat.completion.chunk", "choices": []},
        {"id": "c", "object": "chat.completion.chunk", "choices": [], "error": ""},
        OpenAIChatCompletionChunk.model_validate(
            {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": []}
        ),
        MagicMock(),
    ],
)
def test_raise_for_error_chunk_passes_a_completion_chunk(chunk: Any) -> None:
    raise_for_error_chunk(chunk)
