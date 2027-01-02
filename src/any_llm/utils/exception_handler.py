from __future__ import annotations

import functools
import os
import re
import warnings
from collections.abc import Callable, Mapping
from decimal import Decimal, DecimalException
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias, TypeVar

from pydantic import BaseModel, ValidationError

from any_llm.exceptions import (
    AnyLLMError,
    AuthenticationError,
    ContentFilterError,
    ContextLengthExceededError,
    GatewayTimeoutError,
    InsufficientFundsError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    ProviderFileNotFoundError,
    RateLimitError,
    UpstreamProviderError,
)
from any_llm.utils.aio import aclose_quietly

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

F = TypeVar("F", bound="Callable[..., Any]")

# A provider's own pick for an SDK exception; None defers to the shared classification.
ExceptionClassifier: TypeAlias = Callable[[Exception], type[AnyLLMError] | None]


ANY_LLM_UNIFIED_EXCEPTIONS_ENV = "ANY_LLM_UNIFIED_EXCEPTIONS"

_DEPRECATION_WARNING = (
    "Provider-specific exceptions will be converted to unified any-llm exceptions "
    "(e.g., RateLimitError, AuthenticationError) in a future version. "
    "To enable this behavior now, pass unified_exceptions=True when creating a provider "
    "or set the environment variable ANY_LLM_UNIFIED_EXCEPTIONS=1. "
    "The original exception will be available in the original_exception attribute."
)


# Message/type-name patterns tried in order; the first match wins, so more
# specific patterns must stay ahead of broader ones (for example the API-key
# patterns before the bare "invalid"). Anything unmatched becomes a ProviderError.
_ERROR_PATTERNS: tuple[tuple[str, type[AnyLLMError]], ...] = (
    # The interpreter's own wording for a bad call, raised before anything is sent.
    # First, because parameter names in the message ("safety_settings", "auth_token")
    # would otherwise match the broader patterns below.
    (
        (
            r"got an unexpected keyword argument|got multiple values for (?:keyword )?argument|"
            r"missing \d+ required (?:positional |keyword-only )?arguments?|"
            r"takes (?:from \d+ to )?\d+ positional arguments? but"
        ),
        InvalidRequestError,
    ),
    # A 200 body the SDK cannot parse (openai-style APIResponseValidationError, mistralai's
    # ResponseValidationError) is a provider fault. Ahead of the broad patterns, because the
    # SDK's "invalid" wording and the field paths it embeds would otherwise pick the class.
    # Matched by name, not by 2xx status: Anthropic raises mid-stream errors with the stream's 200.
    (r"responsevalidation", ProviderError),
    # Gemini's quota failure is a transient rate limit, even though its message
    # opens with the same "exceeded your current quota" wording OpenAI uses for
    # an exhausted account. Its RESOURCE_EXHAUSTED status and per-metric line
    # are the distinguishing markers, so they win over the billing pattern
    # below. A structured billing code is checked before message patterns, so
    # it still takes precedence over these markers.
    (r"(?<![a-z0-9_])resource[ _]exhausted(?![a-z0-9_])|quota exceeded for metric", RateLimitError),
    # Exhausted quota or balance is a billing failure, not a rate limit: retrying
    # cannot help until the account is topped up. Ahead of the rate-limit pattern,
    # whose "quota exceeded" would otherwise claim the message-only shape. The
    # code-shaped alternatives match only as complete tokens, so an unrelated
    # identifier such as "billing_error_handler" does not classify as billing.
    (
        (
            r"(?<![a-z0-9_])(?:insufficient[ _]quota|insufficient[ _]balance|billing_error)(?![a-z0-9_])"
            r"|exceeded your current quota"
        ),
        InsufficientFundsError,
    ),
    # botocore names the error code in parentheses; the bare word "throttle" can be a parameter name.
    (r"ratelimit|rate_limit|too many requests|rate limit|quota exceeded|\(throttlingexception\)", RateLimitError),
    (
        (
            r"auth|permission|invalid api key|invalid key|unauthorized|authentication|"
            r"permission denied|access denied|forbidden|invalid_api_key|api key not found|api key invalid|"
            r"api key not valid|incorrect api key|not valid.*api key|"
            r"api key.*invalid|invalid.*api key"
        ),
        AuthenticationError,
    ),
    (
        (
            r"context.*length|length.*context|token limit|maximum.*length|"
            r"prompt is too long|exceeds the maximum number of tokens"
        ),
        ContextLengthExceededError,
    ),
    (r"notfound|not_found|model not found|does not exist|model.*not.*found", ModelNotFoundError),
    (
        r"content.*(filter|policy)|(filter|policy).*content|safety|moderation|blocked|harmful content",
        ContentFilterError,
    ),
    (r"invalid|badrequest|validation", InvalidRequestError),
    (r"insufficient.*funds|payment.*required|budget.*exceeded", InsufficientFundsError),
    (r"bad.*gateway|upstream.*error|upstream.*provider", UpstreamProviderError),
    (r"gateway.*timeout", GatewayTimeoutError),
    (r"timeout|connection|network|server|internal|service|service unavailable", ProviderError),
)

# Statuses that identify the failure on their own. Checked before the message
# patterns, because the status is what the provider actually returned while a
# message match is a guess: a 500 whose body happens to mention "policy" is a
# provider outage, not a content-filter rejection. The 402/502/504 entries also
# align the code with what those exception docstrings already claim.
_STATUS_ERROR_CLASSES: dict[int, type[AnyLLMError]] = {
    401: AuthenticationError,
    402: InsufficientFundsError,
    403: AuthenticationError,
    404: ModelNotFoundError,
    429: RateLimitError,
    502: UpstreamProviderError,
    504: GatewayTimeoutError,
}

# "The request was rejected", where the status says that much but only the
# message says why. ContextLengthExceededError and ContentFilterError have no
# status of their own (OpenAI returns 400 for both), and some providers report a
# bad API key as a 400, so the patterns still decide here. InvalidRequestError
# is the floor when nothing more specific matches.
_REJECTED_REQUEST_STATUSES = frozenset({400, 422})

# Every class the shared classification can pick. convert_exception passes the
# metadata keywords to whichever class wins, and other AnyLLMError subclasses
# (MissingApiKeyError, BatchNotCompleteError) reject them, so a provider's pick
# is limited to this set.
_CLASSIFIABLE_ERRORS: frozenset[type[AnyLLMError]] = frozenset(
    {
        *(error_class for _pattern, error_class in _ERROR_PATTERNS),
        *_STATUS_ERROR_CLASSES.values(),
        InvalidRequestError,
        ProviderError,
    }
)


_URL_PATTERN = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)


def _classify_by_message(exc_text: str) -> type[AnyLLMError]:
    """First matching pattern in the ordered table, else ProviderError."""
    for pattern, error_class in _ERROR_PATTERNS:
        if re.search(pattern, exc_text):
            return error_class
    return ProviderError


# Structured error codes that mean the account is out of money, whatever status
# carries them. OpenAI reports an exhausted quota as 429 insufficient_quota, which
# the status table alone would call a rate limit, and some OpenAI-compatible
# gateways report an empty balance the same way. Anthropic's billing_error type
# normally arrives as 402, but the code is unambiguous on its own. A true rate
# limit (rate_limit_exceeded, RESOURCE_EXHAUSTED) is deliberately absent.
_BILLING_ERROR_CODES: frozenset[str] = frozenset({"insufficient_quota", "insufficient_balance", "billing_error"})


def _classify(
    exc_text: str,
    status_code: int | None,
    code: str | None = None,
    error_type: str | None = None,
) -> type[AnyLLMError]:
    """Pick the unified exception class for a failure.

    A structured billing code wins first, because it is more specific than the
    status that carries it. Then the HTTP status where it is unambiguous, and
    the message patterns otherwise, so a provider that returns an unhelpful body
    still classifies correctly and a message coincidence cannot override a
    status the provider actually sent.
    """
    for value in (code, error_type):
        if value is not None and value.strip().lower() in _BILLING_ERROR_CODES:
            return InsufficientFundsError

    if status_code is None:
        return _classify_by_message(exc_text)

    keyed = _STATUS_ERROR_CLASSES.get(status_code)
    if keyed is not None:
        return keyed

    if status_code in _REJECTED_REQUEST_STATUSES:
        by_message = _classify_by_message(exc_text)
        # ProviderError is the table's "nothing matched" outcome. A rejected
        # request is the caller's problem, not a provider fault.
        return InvalidRequestError if by_message is ProviderError else by_message

    if status_code >= 500:
        return ProviderError

    # Any other status (3xx, 409, 413, ...) carries no agreed meaning here, so
    # the message patterns stay in charge.
    return _classify_by_message(exc_text)


class _ErrorMetadata(NamedTuple):
    """Structured HTTP fields recovered from a provider SDK exception."""

    status_code: int | None
    code: str | None
    param: str | None
    error_type: str | None


def _extract_status_code(exception: Exception) -> int | None:
    """Read the HTTP status off the exception, or off its attached response."""
    # Most SDKs spell it status_code; some (aiohttp, typesafe-sdk) spell it status
    for name in ("status_code", "status"):
        status_code = getattr(exception, name, None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            return status_code

    response = getattr(exception, "response", None)
    if response is not None:
        # httpx and requests spell it status_code; aiohttp spells it status
        for name in ("status_code", "status"):
            response_status = getattr(response, name, None)
            if isinstance(response_status, int) and not isinstance(response_status, bool):
                return response_status

    # botocore's ClientError keeps the parsed response as a dict. An EventStreamError
    # raised mid-stream has no ResponseMetadata, so it stays None.
    if isinstance(response, dict):
        metadata = response.get("ResponseMetadata")
        response_status = metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None
        if isinstance(response_status, int) and not isinstance(response_status, bool):
            return response_status

    return None


def _error_body_dicts(exception: Exception) -> tuple[dict[str, Any], ...]:
    """Dicts to read structured error fields from, in precedence order.

    The OpenAI client unwraps a ``{"error": {...}}`` response body before
    constructing the exception, so the fields usually sit at the top level of
    ``body``. Other SDKs keep the nesting, and there the inner ``error`` dict is
    the authoritative detail while the outer dict is only an envelope: Anthropic
    sends a literal ``{"type": "error", "error": {"type": "invalid_request_error"}}``,
    so the nested dict has to win to avoid reporting ``error_type="error"``.
    """
    body = getattr(exception, "body", None)
    if not isinstance(body, dict):
        return _botocore_error_dicts(exception)

    nested = body.get("error")
    if isinstance(nested, dict):
        return (nested, body)
    return (body,)


def _botocore_error_dicts(exception: Exception) -> tuple[dict[str, Any], ...]:
    """Botocore's ``response["Error"]``, with its ``Code`` under the lowercase name the other SDKs use."""
    response = getattr(exception, "response", None)
    error = response.get("Error") if isinstance(response, dict) else None
    if not isinstance(error, dict):
        return ()
    # Unmodeled errors parse with an empty Code.
    return ({"code": error.get("Code") or None},)


def _extract_string_field(exception: Exception, name: str, bodies: tuple[dict[str, Any], ...]) -> str | None:
    """Read a string field off the exception, falling back to the response body."""
    value = getattr(exception, name, None)
    if isinstance(value, str):
        return value

    for body in bodies:
        body_value = body.get(name)
        if isinstance(body_value, str):
            return body_value

    return None


def _extract_error_metadata(exception: Exception) -> _ErrorMetadata:
    """Pull structured HTTP metadata off a provider SDK exception, best-effort.

    Provider-agnostic and non-raising: every field is optional, and a provider
    that does not report one (or a non-HTTP failure such as a timeout) simply
    yields ``None`` for it. ``getattr`` is used deliberately here because the
    incoming exception is an arbitrary third-party SDK type whose attributes are
    not statically known.
    """
    bodies = _error_body_dicts(exception)
    return _ErrorMetadata(
        status_code=_extract_status_code(exception),
        code=_extract_string_field(exception, "code", bodies),
        param=_extract_string_field(exception, "param", bodies),
        error_type=_extract_string_field(exception, "type", bodies),
    )


def _header_value(exception: Exception, names: tuple[str, ...]) -> str | None:
    """Return the first usable header among ``names`` from the exception, then its response.

    ``httpx.Headers`` lookups are case-insensitive, but a plain dict is not, so
    callers pass both spellings. Only a string or a plain int is usable; bool is
    excluded because ``True`` would stringify to ``"True"``.
    """
    for headers in (
        getattr(exception, "headers", None),
        getattr(getattr(exception, "response", None), "headers", None),
    ):
        get_header = getattr(headers, "get", None)
        if not callable(get_header):
            continue

        for name in names:
            value = get_header(name)
            if isinstance(value, str):
                return value
            if isinstance(value, int) and not isinstance(value, bool):
                return str(value)

    return None


_RETRY_INFO_TYPE = "type.googleapis.com/google.rpc.RetryInfo"

# Fixed-point formatting writes out every digit of the exponent, so a value such
# as "1e999999" would become a megabyte-long string; no real delay needs this many.
_MAX_DELAY_EXPONENT = 18


def _to_seconds(value: str, per_second: int) -> str | None:
    """Convert a count of 1/per_second-second units to a decimal seconds string, or None if it is not a valid count."""
    try:
        count = Decimal(value.strip())
        if not count.is_finite() or count < 0 or abs(count.adjusted()) > _MAX_DELAY_EXPONENT:
            return None
        return format(count / per_second, "f")
    except DecimalException:  # not a number, or too large to divide
        return None


def _google_retry_delay(exception: Exception) -> str | None:
    """Return the ``retryDelay`` of a ``google.rpc.RetryInfo`` in the error body, as seconds.

    Gemini sends no ``Retry-After`` header on a 429. It puts the delay in the
    body's ``error.details`` instead, as a protobuf Duration string such as
    ``"20s"``, and google-genai keeps that body on the exception's ``details``.
    """
    body = getattr(exception, "details", None)
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    if not isinstance(details, list):
        return None

    for detail in details:
        if isinstance(detail, dict) and detail.get("@type") == _RETRY_INFO_TYPE:
            delay = detail.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                return _to_seconds(delay[:-1], 1)
    return None


def _extract_retry_after(exception: Exception) -> str | None:
    """Read the retry delay off the exception or its attached response.

    ``Retry-After`` is returned verbatim, because it is either a number of
    seconds or an HTTP-date and normalizing it would throw away the caller's
    ability to tell the two apart. When it is absent, ``retry-after-ms`` (sent
    by some SDKs and APIs) is converted to seconds, and after that a Google
    ``RetryInfo`` in the error body, which is where Gemini sends its delay.
    """
    retry_after = _header_value(exception, ("retry-after", "Retry-After"))
    if retry_after is not None:
        return retry_after

    retry_after_ms = _header_value(exception, ("retry-after-ms", "Retry-After-Ms"))
    if retry_after_ms is not None:
        return _to_seconds(retry_after_ms, 1000)
    return _google_retry_delay(exception)


def _provider_pick(classify: ExceptionClassifier, exception: Exception) -> type[AnyLLMError] | None:
    """Return the provider's class for ``exception``, or None to defer to the shared classification."""
    try:
        picked = classify(exception)
        usable = picked in _CLASSIFIABLE_ERRORS
    except Exception:
        # A failing hook must not replace the provider's error with its own.
        return None
    return picked if usable else None


def convert_exception(
    exception: Exception,
    provider_name: str,
    *,
    classify: ExceptionClassifier | None = None,
) -> AnyLLMError:
    """Convert a provider-specific exception to an AnyLLMError.

    Uses the class ``classify`` picks when it picks one of the shared classes.
    Otherwise classifies by the HTTP status the provider returned where that is
    unambiguous, falling back to the exception's type name and message content.
    Structured HTTP metadata the SDK exposed (``status_code``, ``code``,
    ``param``, ``type``) is carried onto the unified exception so
    consumers can classify a failure without unwrapping ``original_exception``,
    and a :class:`~any_llm.exceptions.RateLimitError` additionally carries the
    retry delay when the provider sent one: its ``Retry-After`` header, else
    ``retry-after-ms`` in seconds, else a Google ``RetryInfo`` in the error body.

    Args:
        exception: The original exception from the SDK
        provider_name: Name of the provider that raised the exception
        classify: The provider's classification, for SDK exceptions whose
            status and message mislead the shared one. Ignored when it raises
            or returns a class outside the shared set.

    Returns:
        An AnyLLMError subclass instance

    """
    if isinstance(exception, AnyLLMError):
        return exception

    metadata = _extract_error_metadata(exception)
    error_class = _provider_pick(classify, exception) if classify is not None else None
    if error_class is None:
        # URLs are dropped because some SDKs prefix the request endpoint, and a hostname such as
        # "safety-api" or "auth-proxy" must not decide the class.
        message = _URL_PATTERN.sub("", str(exception))
        exc_text = f"{type(exception).__name__.lower()} {message.lower()}"
        error_class = _classify(exc_text, metadata.status_code, code=metadata.code, error_type=metadata.error_type)

    error = error_class(
        message=str(exception),
        original_exception=exception,
        provider_name=provider_name,
        status_code=metadata.status_code,
        code=metadata.code,
        param=metadata.param,
        error_type=metadata.error_type,
    )
    # Assigned after construction rather than passed in: retry_after exists only
    # on RateLimitError, and the shared construction site above is typed against
    # the base class. isinstance keeps the attribute access type-checked.
    if isinstance(error, RateLimitError):
        error.retry_after = _extract_retry_after(exception)
    return error


_STREAM_ERROR_MESSAGE = "The provider reported an error during streaming"
_MIN_ERROR_STATUS = 400
_MAX_STATUS = 599


def _chunk_field(chunk: Any, name: str) -> Any:
    """Read ``name`` off a mapping, or off an SDK model that keeps unknown fields as attributes."""
    if isinstance(chunk, Mapping):
        return chunk.get(name)
    if isinstance(chunk, BaseModel):
        return getattr(chunk, name, None)
    return None


def raise_for_error_chunk(chunk: Any) -> None:
    """Raise the provider's failure when a streamed chunk is an error payload, not a completion chunk.

    Some OpenAI-compatible SDKs (Fireworks among them) yield an ``{"error": {...}}`` SSE event
    as if it were a chunk, and older OpenAI-compatible servers send a flat
    ``{"object": "error", ...}``. Validating either as a ``ChatCompletionChunk`` fails on
    fields the payload never had, which hides the provider's message behind a schema error.

    Raises regardless of ``ANY_LLM_UNIFIED_EXCEPTIONS``, since there is no SDK exception to
    re-raise in its place. The class is the one ``convert_exception`` would pick from the
    status the body carries, else from its message, type and code. The exception handler
    fills in ``provider_name``.
    """
    error = _chunk_field(chunk, "error")
    # An empty mapping is still an error payload; only a falsy non-mapping (``"error": null``) is not.
    if isinstance(error, Mapping):
        body = error
    elif error:
        body = {"message": str(error)}
    elif _chunk_field(chunk, "object") == "error":
        body = chunk
    else:
        return

    message = _chunk_field(body, "message")
    if not isinstance(message, str) or not message:
        message = _STREAM_ERROR_MESSAGE
    code = _chunk_field(body, "code")
    error_type = _chunk_field(body, "type")
    param = _chunk_field(body, "param")

    # OpenRouter-style bodies put the HTTP status in an integer "code".
    status_code = next(
        (
            value
            for value in (_chunk_field(body, "status_code"), _chunk_field(body, "status"), code)
            if isinstance(value, int) and not isinstance(value, bool) and _MIN_ERROR_STATUS <= value <= _MAX_STATUS
        ),
        None,
    )
    code = code if isinstance(code, str) else None
    error_type = error_type if isinstance(error_type, str) else None
    param = param if isinstance(param, str) else None

    exc_text = " ".join(part for part in (_URL_PATTERN.sub("", message), error_type, code) if part).lower()
    error_class = _classify(exc_text, status_code, code=code, error_type=error_type)
    raise error_class(message=message, status_code=status_code, code=code, param=param, error_type=error_type)


def _handle_exception(
    exception: Exception,
    provider_name: str,
    *,
    file_operation: bool = False,
    unified_exceptions: bool | None = None,
    classify: ExceptionClassifier | None = None,
) -> None:
    """Handle an exception based on the unified exceptions flag.

    Args:
        exception: The original exception
        provider_name: Name of the provider for error context
        file_operation: Whether a missing resource refers to a file.
        unified_exceptions: Per-instance override; None defers to the environment variable.
        classify: The provider's classification, passed to ``convert_exception``.

    Raises:
        AnyLLMError: If unified exceptions are enabled
        Exception: The original exception if unified exceptions are disabled
        pydantic.ValidationError: Always re-raised unchanged
        NotImplementedError: Always re-raised unchanged

    """
    # AnyLLMError subclasses are already unified exceptions and should not be re-processed
    # or trigger the deprecation warning. One raised by any-llm's own conversion code
    # (raise_for_error_chunk, a truncated stream) does not know which provider it ran for.
    if isinstance(exception, AnyLLMError):
        if exception.provider_name is None:
            exception.provider_name = provider_name
        raise exception

    # When using response_format with a Pydantic model, acompletion() deserializes the
    # response content via model_validate_json. If the LLM produces output that doesn't
    # conform to the schema, pydantic raises ValidationError. This should bubble up unchanged.
    # See: https://github.com/mozilla-ai/any-llm/issues/799
    if isinstance(exception, ValidationError):
        raise exception

    # A feature the provider does not implement is reported before anything is sent. That is a
    # capability gap, not a provider fault, so it keeps its type for callers to catch.
    if isinstance(exception, NotImplementedError):
        raise exception

    # Resolved at raise time rather than at construction, so a process that flips the
    # environment variable after building a provider still sees the change.
    if unified_exceptions is None:
        unified_exceptions = os.environ.get(ANY_LLM_UNIFIED_EXCEPTIONS_ENV, "").lower() in ("1", "true", "yes", "on")

    if unified_exceptions:
        converted = convert_exception(exception, provider_name, classify=classify)
        # Only the shared 404 outcome becomes a missing file, so a provider's own pick stands.
        if file_operation and converted.status_code == 404 and isinstance(converted, ModelNotFoundError):
            converted = ProviderFileNotFoundError(
                message=converted.message,
                original_exception=exception,
                provider_name=provider_name,
                status_code=404,
                code=converted.code,
                param=converted.param,
                error_type=converted.error_type,
            )
        raise converted from exception

    warnings.warn(
        _DEPRECATION_WARNING,
        DeprecationWarning,
        stacklevel=4,  # Point to the user's code, not internal handlers
    )
    raise exception


class _ExceptionHandlingAsyncIterator:
    """Handle streaming exceptions while allowing immediate cleanup before iteration."""

    def __init__(self, async_iter: Any, handle: Callable[[Exception], None]) -> None:
        self._async_iter = async_iter
        self._iterator: AsyncIterator[Any] | None = None
        self._handle = handle
        self._closed = False

    def __aiter__(self) -> _ExceptionHandlingAsyncIterator:
        return self

    async def __anext__(self) -> Any:
        if self._closed:
            raise StopAsyncIteration
        try:
            if self._iterator is None:
                self._iterator = aiter(self._async_iter)
            return await anext(self._iterator)
        except StopAsyncIteration:
            await self.aclose()
            raise
        except Exception as exc:
            try:
                self._handle(exc)
            finally:
                await self.aclose()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await aclose_quietly(self._async_iter)


def provider_exception_handler(provider: Any, *, file_operation: bool = False) -> Callable[[Exception], None]:
    """Bind ``_handle_exception`` to a provider's name, unified-exceptions setting and classifier.

    A ``functools.partial`` rather than a closure, because a closure would add a
    frame and the deprecation warning's ``stacklevel`` would no longer point at
    the caller.
    """
    return functools.partial(
        _handle_exception,
        provider_name=getattr(provider, "PROVIDER_NAME", "unknown"),
        file_operation=file_operation,
        unified_exceptions=getattr(provider, "_unified_exceptions", None),
        classify=getattr(provider, "_classify_exception", None),
    )


def handle_exceptions(*, wrap_streaming: bool = False, file_operation: bool = False) -> Callable[[F], F]:
    """Handle exceptions in async methods.

    This decorator wraps async methods to catch provider-specific exceptions
    and convert them to unified AnyLLMError subclasses (when enabled).
    It expects the decorated method to be a method on a class with a
    `PROVIDER_NAME` attribute, and uses its `_classify_exception` when present.

    Args:
        file_operation: Classify a missing resource as a file rather than a model.
        wrap_streaming: If True, the result will be wrapped with an async iterator
            wrapper if it's an async iterator. This is useful for streaming responses
            where exceptions may occur during iteration.

    Returns:
        A decorator function.

    """

    def decorator(func: F) -> F:
        if wrap_streaming:

            @functools.wraps(func)
            async def streaming_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    result = await func(self, *args, **kwargs)
                except Exception as e:
                    provider_exception_handler(self, file_operation=file_operation)(e)
                    return None  # unreachable, but helps type checkers

                # Check if result is an async iterator (streaming response)
                # If so, wrap it to handle exceptions during iteration
                if hasattr(result, "__aiter__"):
                    return _ExceptionHandlingAsyncIterator(
                        result, provider_exception_handler(self, file_operation=file_operation)
                    )

                # Non-streaming response, return as-is
                return result

            return streaming_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return await func(self, *args, **kwargs)
            except Exception as e:
                provider_exception_handler(self, file_operation=file_operation)(e)

        return wrapper  # type: ignore[return-value]

    return decorator
