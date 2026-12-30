# ruff: noqa: D107
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from typing_extensions import override

if TYPE_CHECKING:
    from any_llm.types.completion import ParsedChatCompletion


class AnyLLMError(Exception):
    """Base exception for all any-llm errors.

    All custom exceptions in any-llm inherit from this class. It preserves
    the original exception for debugging while providing a unified interface.

    The structured HTTP fields are populated best-effort by
    :func:`any_llm.utils.exception_handler.convert_exception` from whatever the
    provider SDK exposed, so a consumer can classify a failure without reaching
    into ``original_exception`` and coupling to a specific SDK's attribute
    layout. Any field a provider does not report stays ``None``, and a non-HTTP
    failure (timeout, connection error) reports ``status_code=None``.

    Attributes:
        message: Human-readable error message
        original_exception: The original SDK exception that triggered this error
        provider_name: Name of the provider that raised the error (if available)
        status_code: HTTP status the provider returned, when the failure was an
            HTTP error. A response the SDK could not parse keeps its own status,
            so a ``ProviderError`` can carry a 2xx.
        code: Provider-specific error code from the response body
        param: Request field the provider flagged as the cause
        error_type: Provider-specific error category (OpenAI's ``type``, e.g.
            ``"invalid_request_error"``). Named ``error_type`` to avoid
            shadowing the builtin on the exception instance.

    """

    default_message: str = "An error occurred"

    def __init__(
        self,
        message: str | None = None,
        original_exception: Exception | None = None,
        provider_name: str | None = None,
        *,
        status_code: int | None = None,
        code: str | None = None,
        param: str | None = None,
        error_type: str | None = None,
    ) -> None:
        self.message = message or self.default_message
        super().__init__(self.message)
        self.original_exception = original_exception
        self.provider_name = provider_name
        self.status_code = status_code
        self.code = code
        self.param = param
        self.error_type = error_type

    @override
    def __str__(self) -> str:
        """Return string representation of the exception."""
        if self.provider_name:
            return f"[{self.provider_name}] {self.message}"
        return self.message


class RateLimitError(AnyLLMError):
    """Raised when the API rate limit is exceeded.

    Attributes:
        retry_after: Value of the ``Retry-After`` header, when the server
            provides one.  May be a number of seconds or an HTTP-date string.
            Without it, ``retry-after-ms`` or a Google ``RetryInfo`` in the
            error body (Gemini's ``retryDelay``), converted to seconds.

    """

    default_message = "Rate limit exceeded"

    def __init__(
        self,
        message: str | None = None,
        original_exception: Exception | None = None,
        provider_name: str | None = None,
        retry_after: str | None = None,
        *,
        status_code: int | None = None,
        code: str | None = None,
        param: str | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(
            message,
            original_exception,
            provider_name,
            status_code=status_code,
            code=code,
            param=param,
            error_type=error_type,
        )
        self.retry_after = retry_after


class AuthenticationError(AnyLLMError):
    """Raised when authentication with the provider fails."""

    default_message = "Authentication failed"


class InvalidRequestError(AnyLLMError):
    """Raised when the request to the provider is invalid."""

    default_message = "Invalid request"


class ProviderError(AnyLLMError):
    """Raised when the provider encounters an internal error."""

    default_message = "Provider error"


class IncompleteStreamError(ProviderError):
    """Raised when a provider's stream closes before its completing event.

    Chunks received before the cut have already been yielded, so the response is
    partial. The completing event is the provider's own: a ``finish_reason``,
    Anthropic's ``message_stop``, Cohere's ``message-end``, Ollama's ``done``.
    """

    default_message = "The stream ended before the response was complete"


class ContentFilterError(AnyLLMError):
    """Raised when content is blocked by the provider's safety filter."""

    default_message = "Content blocked by safety filter"


class ProviderFileNotFoundError(AnyLLMError):
    """Raised when a provider-hosted file is missing or inaccessible."""

    default_message = "File not found"


class ModelNotFoundError(AnyLLMError):
    """Raised when the requested model is not found or not available."""

    default_message = "Model not found"


class ContextLengthExceededError(AnyLLMError):
    """Raised when the input exceeds the model's maximum context length."""

    default_message = "Context length exceeded"


class MissingApiKeyError(AnyLLMError):
    """Raised when a required API key is not provided."""

    def __init__(self, provider_name: str, env_var_name: str) -> None:
        self.env_var_name = env_var_name

        message = (
            f"No {provider_name} API key provided. "
            f"Please provide it in the config or set the {env_var_name} environment variable."
        )

        super().__init__(message, provider_name=provider_name)


class UnsupportedProviderError(AnyLLMError):
    """Raised when an unsupported provider is specified."""

    def __init__(self, provider_key: str, supported_providers: list[str]) -> None:
        self.provider_key = provider_key
        self.supported_providers = supported_providers

        message = f"'{provider_key}' is not a supported provider. Supported providers: {', '.join(supported_providers)}"

        super().__init__(message)


class UnsupportedParameterError(AnyLLMError):
    """Raised when a parameter is not supported by the provider."""

    def __init__(self, parameter_name: str, provider_name: str, additional_message: str | None = None) -> None:
        self.parameter_name = parameter_name

        message = f"'{parameter_name}' is not supported for {provider_name}"
        if additional_message is not None:
            message = f"{message}.\n{additional_message}"

        super().__init__(message, provider_name=provider_name)


class InsufficientFundsError(AnyLLMError):
    """Raised when the user's budget or credits are exhausted (HTTP 402)."""

    default_message = "Insufficient funds or budget exceeded"


class UpstreamProviderError(AnyLLMError):
    """Raised when the upstream provider is unreachable or returns an error (HTTP 502)."""

    default_message = "Upstream provider error"


class GatewayTimeoutError(AnyLLMError):
    """Raised when the gateway times out waiting for the upstream provider (HTTP 504)."""

    default_message = "Gateway timeout waiting for upstream provider"


class _FinishReasonError(AnyLLMError):
    """Base for errors raised when structured output parsing is stopped by a non-stop finish reason.

    Attributes:
        completion: The partial ``ParsedChatCompletion`` that was returned
            before the finish reason interrupted parsing.

    """

    def __init__(self, *, completion: ParsedChatCompletion[Any], message: str | None = None) -> None:
        self.completion = completion
        super().__init__(message=message)


class LengthFinishReasonError(_FinishReasonError):
    """Raised when a structured output response is truncated (``finish_reason='length'``).

    The partial completion is available via the ``completion`` attribute.
    """

    default_message = "Could not parse response content as the length limit was reached"


class ContentFilterFinishReasonError(_FinishReasonError):
    """Raised when a structured output response is blocked by a content filter.

    The partial completion is available via the ``completion`` attribute.
    """

    default_message = "Could not parse response content as the request was rejected by the content filter"


class BatchNotCompleteError(AnyLLMError):
    """Raised when retrieve_batch_results is called on a non-completed batch."""

    def __init__(self, batch_id: str, status: str, provider_name: str | None = None):
        self.batch_id = batch_id
        self.batch_status = status
        message = (
            f"Batch '{batch_id}' is not yet complete (status: {status}). "
            f"Call retrieve_batch() to check the current status."
        )
        super().__init__(message=message, provider_name=provider_name)
