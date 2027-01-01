# mypy: disable-error-code="no-untyped-call"
from __future__ import annotations

import asyncio
import functools
import json
import os
import threading
from collections.abc import AsyncIterator, Callable
from time import time
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import (
    BatchNotCompleteError,
    InvalidRequestError,
    MissingApiKeyError,
    ProviderError,
    UnsupportedParameterError,
)
from any_llm.logging import logger
from any_llm.providers.anthropic.base import _messages_betas
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
from any_llm.types.messages import (
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    MessageDeltaEvent,
    MessageResponse,
    MessageStartEvent,
    MessageStopEvent,
    MessageStreamEvent,
)
from any_llm.types.model import Model
from any_llm.utils.embedding import apply_encoding_format, pop_encoding_format
from any_llm.utils.structured_output import normalize_output_config

# Outside the guarded block below: it needs no AWS SDK, and the per-model Messages answer must
# work on the class even when boto3 is not installed.
from .pegasus import convert_pegasus_response, convert_pegasus_stream_event, is_pegasus_model, pegasus_body
from .stability import convert_stability_response, stability_edit_body
from .utils import _is_anthropic_model, _uses_native_output_config

MISSING_PACKAGES_ERROR = None
try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    from botocore.tokens import ScopedEnvTokenProvider

    from .utils import (
        _client_side_stop_sequences,
        _convert_bedrock_batch_output_to_result,
        _convert_bedrock_job_to_openai_batch,
        _convert_params,
        _convert_response,
        _create_openai_chunk_from_aws_chunk,
        _create_openai_embedding_response_from_aws,
        _cut_at_stop_sequence,
        _cut_stream_at_stop_sequence,
        _is_llama_model,
        _parse_s3_uri,
        _recover_text_tool_call,
        _response_id,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from any_llm.types.batch import Batch, BatchResult
    from any_llm.types.image import ImageEditParams, ImagesResponse
    from any_llm.types.messages import MessagesParams, ParsedBetaMessage, ParsedMessage

# Claude's Messages body on Bedrock carries the API version and the betas in the body itself,
# since InvokeModel has no Anthropic headers.
_ANTHROPIC_BEDROCK_VERSION = "bedrock-2023-05-31"

# The anthropic_beta values AWS documents for Claude on InvokeModel (the Bedrock user guide's
# Claude Messages pages). Bedrock answers any other value with a 400 "invalid beta flag".
_BEDROCK_BETAS = frozenset(
    {
        "compact-2026-01-12",
        "compact-2026-09-04",
        "computer-use-2024-10-22",
        "computer-use-2025-01-24",
        "computer-use-2025-11-24",
        "context-1m-2025-08-07",
        "context-management-2025-06-27",
        "dev-full-thinking-2025-05-14",
        "effort-2025-11-24",
        "fallback-credit-2026-06-01",
        "fine-grained-tool-streaming-2025-05-14",
        "inline-tools-2026-09-15",
        "interleaved-thinking-2025-05-14",
        "mid-conversation-effort-2026-08-01",
        "mid-conversation-output-config-2026-07-01",
        "mid-conversation-tool-changes-2026-07-01",
        "output-128k-2025-02-19",
        "per-message-effort-2026-07-01",
        "per-turn-control-2026-07-01",
        "thinking-binding-controls-2026-08-01",
        "thinking-display-updates-2026-08-18",
        "token-efficient-tools-2025-02-19",
        "tool-examples-2025-10-29",
        "tool-search-tool-2025-10-19",
    }
)

# `thinking.display: "updates"` is a beta on every platform; InvokeModel reads the beta only from
# the body, and answers "updates" without it as an unknown display value.
_THINKING_DISPLAY_UPDATES_BETA = "thinking-display-updates-2026-08-18"
_BEDROCK_THINKING_DISPLAYS = frozenset({"summarized", "omitted", "updates"})

# The InvokeModel request fields beside the model body; image edit sends every other keyword
# argument as a body field.
_INVOKE_MODEL_OPTIONS = frozenset(
    {"guardrailIdentifier", "guardrailVersion", "trace", "performanceConfigLatency", "serviceTier", "requestMetadata"}
)

_APPLICATION_INFERENCE_PROFILE = ":application-inference-profile/"

_MESSAGE_STREAM_EVENT_TYPES: dict[str, type[MessageStreamEvent]] = {
    "message_start": MessageStartEvent,
    "message_delta": MessageDeltaEvent,
    "message_stop": MessageStopEvent,
    "content_block_start": ContentBlockStartEvent,
    "content_block_delta": ContentBlockDeltaEvent,
    "content_block_stop": ContentBlockStopEvent,
}


def _is_cacheable(block: Any) -> bool:
    return (
        isinstance(block, dict)
        and block.get("type") not in {"thinking", "redacted_thinking"}
        and not (block.get("type") == "text" and not block.get("text"))
        and not block.get("defer_loading")
    )


def _mark_last_cacheable(holder: dict[str, Any], key: str, cache_control: dict[str, Any]) -> bool:
    content = holder.get(key)
    if isinstance(content, str):
        if not content:
            return False
        holder[key] = [{"type": "text", "text": content, "cache_control": cache_control}]
        return True
    for block in reversed(content or []):
        if _is_cacheable(block):
            block.setdefault("cache_control", cache_control)
            return True
    return False


def _place_cache_breakpoint(body: dict[str, Any], cache_control: dict[str, Any]) -> None:
    """Move a top-level `cache_control` onto the last cacheable block, where Anthropic's API applies it.

    Bedrock's InvokeModel integration for Claude Opus 4.6 and earlier answers a top-level
    `cache_control` with a 400 but accepts the same breakpoint on a block. The prompt prefix runs
    tools, system, then messages, so the search runs backward from the last message. A block that
    already carries its own `cache_control` keeps it.
    """
    holders = [(message, "content") for message in reversed(body["messages"])]
    for holder, key in [*holders, (body, "system"), (body, "tools")]:
        if _mark_last_cacheable(holder, key, cache_control):
            return


def _formatless_output_config(params: MessagesParams) -> dict[str, Any] | None:
    """Return an `output_format` dict that names no format (`effort` alone), else None."""
    if not isinstance(params.output_format, dict):
        return None
    output_config = normalize_output_config(params.output_format)
    return None if "format" in output_config else output_config


def _without_effort_beside_a_format(params: MessagesParams) -> MessagesParams:
    """Drop `effort` from an `output_format` dict that also names a format.

    Converse emulates the format with a forced tool call, and the bridge would send effort as
    `reasoning_effort`, which Converse can only express as extended thinking, which Claude
    refuses beside a forced tool call. Effort alone (no format) is kept.
    """
    if not isinstance(params.output_format, dict) or "effort" not in params.output_format:
        return params
    output_config = normalize_output_config(params.output_format)
    if "format" not in output_config:
        return params
    logger.debug("Dropping output_config effort, which Converse cannot apply beside a structured output format")
    return params.model_copy(
        update={"output_format": {key: value for key, value in output_config.items() if key != "effort"}}
    )


# Returned by the worker instead of letting StopIteration out of next(). asyncio.Future
# refuses to complete with StopIteration, so the end of the stream has to be a sentinel.
_END = object()
_CLOSED = object()


class _OwnedConverseEvents:
    """Serialize ``next`` and ``close`` on one boto3 Converse event stream.

    The SDK stream is synchronous. A read and a close on it must not overlap, and a close
    requested while ``next`` is blocked has to wait until that call returns: cancelling the
    awaiting task does not stop the worker thread inside the socket read.

    ``blocking_next`` takes the read reservation itself. The caller only queues that call,
    and cancelling a job that is still waiting for a thread drops it, so a reservation taken
    on the event loop would stay ``reading`` with nobody left to finish it.
    """

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self._iterator = iter(raw)
        self._lock = threading.Lock()
        self._state: Literal["idle", "reading", "closing", "closed"] = "idle"
        self._on_closed: Callable[[], None] | None = None

    def acquire_read(self) -> bool:
        """Reserve the single in-flight read. Return False when the stream is not idle."""
        with self._lock:
            if self._state != "idle":
                return False
            self._state = "reading"
            return True

    def blocking_next(self) -> Any:
        """Return an event, ``_END`` at natural EOF, or ``_CLOSED`` after close.

        The reservation is taken here, on the worker, so a queued call that cancellation drops
        never leaves the stream stuck in ``reading``. ``next(..., _END)`` turns ``StopIteration``
        into the sentinel inside this thread, so the executor future never completes with it.
        """
        if not self.acquire_read():
            return _CLOSED
        try:
            return next(self._iterator, _END)
        finally:
            self._finish_read()

    def prepare_close(self, on_closed: Callable[[], None]) -> Literal["already", "wait", "close"]:
        """Decide who closes. The caller must not call the SDK close while a read is in flight.

        ``idle`` becomes ``closing``, not ``closed``. ``close_raw`` records ``closed``, and only
        after the SDK close returns, so a close that has not run yet does not look finished.
        """
        with self._lock:
            if self._state == "closed":
                return "already"
            if self._state == "idle":
                self._state = "closing"
                return "close"
            # The read worker closes afterwards. The iterator registers this callback only once.
            if self._state == "reading":
                self._on_closed = on_closed
                self._state = "closing"
            return "wait"

    def close_raw(self) -> None:
        """Close the SDK stream. Only called when no ``next`` is in progress on this stream."""
        try:
            self._raw.close()
        finally:
            with self._lock:
                self._state = "closed"
                on_closed = self._on_closed
                self._on_closed = None
            if on_closed is not None:
                on_closed()

    def _finish_read(self) -> None:
        with self._lock:
            # A close that arrived during this read is the only reason to close here. Doing it
            # after ``next`` returns keeps the SDK close off the socket read.
            close_now = self._state == "closing"
            if not close_now:
                self._state = "idle"
                return
        self.close_raw()


class _ConverseAsyncStream(AsyncIterator[ChatCompletionChunk]):
    """Async iterator that owns a Bedrock Converse event stream from the moment it is opened.

    Construction takes the SDK stream. ``aclose`` therefore closes it before the first read,
    which an async generator cannot do: ``aclose`` never enters a generator that has not started.

    Each event is one ``next`` on a worker thread via ``asyncio.to_thread`` (the default
    executor). The next read is not started until the caller asks for another chunk, and the
    read is reserved on that worker rather than before the job is queued.

    The raw stream is closed exactly once, on exhaustion, on ``aclose`` before any read or
    mid-stream, on a read error, and on cancellation. Close waits, off the event loop, for an
    in-flight ``next`` to return before it calls the SDK close. A close that is only queued
    stays on a shielded executor future, so cancelling its caller does not abandon it.
    An inner async generator also preserves cleanup at shutdown once iteration has started.

    Cancelling the task that is waiting on a read does not interrupt that read. ``next`` on a
    boto3 event stream blocks in a synchronous socket read, and a cancelled asyncio task cannot
    stop the worker thread. Cleanup finishes after the read returns.
    """

    def __init__(self, event_stream: Any, model_id: str, response_id: str) -> None:
        self._events = _OwnedConverseEvents(event_stream)
        self._model_id = model_id
        self._response_id = response_id
        self._tool_index_map: dict[int, int] = {}
        self._created = int(time())
        self._gate = asyncio.Lock()
        self._started: set[int] = set()
        self._finished: set[int] = set()
        self._close_future: asyncio.Future[None] | None = None
        self._iterator = self._iterate()

    @override
    def __aiter__(self) -> _ConverseAsyncStream:
        return self

    @override
    async def __anext__(self) -> ChatCompletionChunk:
        async with self._gate:
            if self._close_future is not None:
                raise StopAsyncIteration
            return await anext(self._iterator)

    async def _iterate(self) -> AsyncIterator[ChatCompletionChunk]:
        try:
            while True:
                try:
                    chunk = await self._next_chunk()
                except StopAsyncIteration:
                    return
                yield chunk
        finally:
            await self.aclose()

    async def _next_chunk(self) -> ChatCompletionChunk:
        while True:
            item = await asyncio.to_thread(self._events.blocking_next)
            if self._close_future is not None or item is _CLOSED:
                raise StopAsyncIteration
            if item is _END:
                unfinished = self._started - self._finished
                if unfinished:
                    msg = (
                        "The stream ended before the provider sent a finish_reason for choice(s) "
                        f"{sorted(unfinished)}; the response is incomplete."
                    )
                    raise ProviderError(msg, provider_name=BedrockProvider.PROVIDER_NAME)
                raise StopAsyncIteration
            chunk = _create_openai_chunk_from_aws_chunk(
                item, self._model_id, self._tool_index_map, self._response_id, self._created
            )
            if chunk is not None:
                for choice in chunk.choices:
                    self._started.add(choice.index)
                    if choice.finish_reason is not None:
                        self._finished.add(choice.index)
                return chunk

    async def aclose(self) -> None:
        # Register close before awaiting anything, including a concurrent read.
        # A reader already inside next() owns cleanup; signal the loop when it
        # finishes instead of borrowing another worker to wait for it.
        if self._close_future is None:
            loop = asyncio.get_running_loop()
            read_finished: asyncio.Future[None] = loop.create_future()

            def signal_closed() -> None:
                loop.call_soon_threadsafe(read_finished.set_result, None)

            action = self._events.prepare_close(signal_closed)
            if action == "close":
                self._close_future = loop.run_in_executor(None, self._events.close_raw)
            else:
                if action == "already":
                    read_finished.set_result(None)
                self._close_future = read_finished
        await asyncio.shield(self._close_future)


class BedrockProvider(AnyLLM):
    """AWS Bedrock Provider using boto3."""

    PROVIDER_NAME = "bedrock"
    ENV_API_KEY_NAME = "AWS_BEARER_TOKEN_BEDROCK"
    ENV_API_BASE_NAME = "AWS_ENDPOINT_URL_BEDROCK_RUNTIME"
    PROVIDER_DOCUMENTATION_URL = "https://aws.amazon.com/bedrock/"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = True
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = True
    SUPPORTS_RERANK = False
    # Stability AI image services only, see `_aimage_edit`.
    SUPPORTS_IMAGE_EDIT = True
    # Claude models only, see `serves_messages_natively`.
    SUPPORTS_MESSAGES_NATIVE = True
    # Support varies by model, see `supports_completion_response_format`.
    SUPPORTS_COMPLETION_RESPONSE_FORMAT = True

    # The Converse conversion turns the bridge's breakpoints into cachePoint blocks, see `_convert_messages`.
    _READS_CACHE_CONTROL_SIDE_CHANNEL: ClassVar[bool] = True

    # boto3's Converse API has no per-request timeout, so it is translated into a per-timeout
    # boto3 client in _completion via _client_for_timeout. A caller-supplied `client=` can't be
    # rebuilt that way, so a timeout is rejected on that path instead.
    TIMEOUT_SUPPORT = "mapped"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    # Bounds the per-timeout client cache in `_client_for_timeout`, so callers deriving
    # `timeout` from a remaining deadline (a different value on every call) can't grow it
    # (and its underlying connection pools) without limit.
    _MAX_TIMEOUT_CLIENTS = 8

    # Keyword arguments that `boto3.Session(...)` itself accepts. Used to build the session in
    # `_verify_and_set_api_key` with the same explicit credentials the real client is later
    # built with, instead of a bare `boto3.Session()` that only sees ambient credentials.
    _SESSION_CREDENTIAL_KWARGS = (
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "region_name",
        "profile_name",
        "botocore_session",
    )

    @override
    def __init__(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        self._custom_client: Any = kwargs.pop("client", None)
        self._custom_control_client: Any = kwargs.pop("control_client", None)
        self._custom_s3_client: Any = kwargs.pop("s3_client", None)
        # Application inference profile ARN to the ID of the foundation model behind it, see `_profile_model_id`.
        self._profile_model_ids: dict[str, str] = {}
        # One lock per ARN, so concurrent first requests share one lookup without holding up other ARNs.
        self._profile_lookup_locks: dict[str, threading.Lock] = {}
        self._profile_lookup_locks_lock = threading.Lock()
        self._session_credential_kwargs = {k: v for k, v in kwargs.items() if k in self._SESSION_CREDENTIAL_KWARGS}
        # profile_name/botocore_session are boto3.Session-only parameters; Session.client() (used
        # to build the runtime/control-plane/S3 clients below) doesn't accept them, so they must
        # not remain in the kwargs forwarded to those calls. aws_access_key_id/
        # aws_secret_access_key/aws_session_token/region_name are valid on both Session() and
        # Session.client() and are left in kwargs unchanged.
        kwargs.pop("profile_name", None)
        kwargs.pop("botocore_session", None)
        super().__init__(api_key=api_key, api_base=api_base, **kwargs)

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for AWS API."""
        return _convert_params(params, kwargs)

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert AWS Bedrock response to OpenAI format."""
        return _convert_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert AWS Bedrock chunk response to OpenAI format."""
        model = kwargs.get("model", "")
        tool_index_map = kwargs.get("tool_index_map")
        chunk = _create_openai_chunk_from_aws_chunk(response, model, tool_index_map)
        if chunk is None:
            msg = "Failed to convert AWS chunk to OpenAI format"
            raise ValueError(msg)
        return chunk

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for AWS Bedrock."""
        # For bedrock, we don't need to convert the params, just pass them through
        return kwargs

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert AWS Bedrock embedding response to OpenAI format."""
        return _create_openai_embedding_response_from_aws(
            response["embedding_data"], response["model"], response["total_tokens"]
        )

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Bedrock foundation models and inference profiles into the model IDs a caller can invoke.

        ``response`` holds ``modelSummaries`` from ``ListFoundationModels`` and ``inferenceProfileSummaries``
        from ``ListInferenceProfiles``, since no single Bedrock API returns both.
        A foundation model is listed only when AWS reports on-demand support for it.
        Any other foundation model is reachable only through an inference profile, which is listed by its own ID.
        """
        # NOTE: AWS marks inferenceTypesSupported as optional.
        # A model that omits it is left out, not assumed to be invocable.
        model_ids = [
            model["modelId"]
            for model in response.get("modelSummaries", [])
            if "ON_DEMAND" in model.get("inferenceTypesSupported", [])
        ]
        model_ids += [profile["inferenceProfileId"] for profile in response.get("inferenceProfileSummaries", [])]
        # AWS doesn't provide a creation date for models.
        return [Model(id=model_id, object="model", created=0, owned_by="aws") for model_id in model_ids]

    @override
    def _owned_clients(self) -> list[object]:
        # A client passed in by the caller is theirs to close.
        owned: list[object] = [] if self._custom_client is not None else [self.client]
        with self._timeout_clients_lock:
            owned.extend(self._timeout_clients.values())
        return owned

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        self.api_base = api_base
        self.kwargs = kwargs
        self._api_key = api_key
        self._timeout_clients: dict[float, Any] = {}
        self._timeout_clients_lock = threading.Lock()
        if self._custom_client is not None:
            self.client = self._custom_client
            self._boto_session = None
            return
        self._boto_session = self._build_boto_session(api_key)
        self.client = self._boto_session.client(
            "bedrock-runtime", endpoint_url=api_base, **self._bedrock_client_kwargs(kwargs)
        )

    def _build_boto_session(self, api_key: str | None) -> Any:
        """Build a ``boto3.Session`` dedicated to this provider instance.

        Built with the same explicit credential kwargs (``aws_access_key_id``, ``profile_name``,
        etc) used for verification, so e.g. an explicit ``profile_name`` is actually honored by
        the real session and not just by the verification check in ``_verify_and_set_api_key``.

        When ``api_key`` (an AWS Bedrock bearer token) is provided, a token provider scoped to
        this session's own in-memory environ mapping is registered on the underlying botocore
        session. This resolves the token per instance instead of requiring the process-wide
        ``AWS_BEARER_TOKEN_BEDROCK`` env var, which is unsafe to mutate under concurrent,
        multi-tenant use.

        Note: passing the *same* ``botocore_session`` object to multiple ``BedrockProvider``
        instances with different ``api_key`` values is not isolated by this scoping, since
        ``register_component`` on a shared botocore session simply overwrites the previous
        registration (last-registration-wins is botocore's own documented behavior). Give each
        provider instance its own ``botocore_session`` if per-instance bearer tokens must not
        interfere with each other.
        """
        session = boto3.Session(**self._session_credential_kwargs)  # type: ignore[attr-defined]
        if api_key:
            session._session.register_component(
                "token_provider",
                ScopedEnvTokenProvider(session._session, environ={self.ENV_API_KEY_NAME: api_key}),
            )
        return session

    def _bedrock_client_kwargs(self, extra_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge caller-supplied kwargs with a bearer-token-aware ``Config``.

        Forces ``signature_version="bearer"`` when an api_key/bearer token was provided, since
        botocore's own auto-detection of bearer auth only looks at the real process environment,
        not the per-instance token provider set up in ``_build_boto_session``. Does not mutate
        ``extra_kwargs`` (typically ``self.kwargs``), so it can be reused for the control-plane
        client too.
        """
        call_kwargs = dict(extra_kwargs)
        user_config = call_kwargs.pop("config", None)
        merged_config = Config(signature_version="bearer") if self._api_key else None
        if user_config is not None:
            merged_config = user_config.merge(merged_config) if merged_config is not None else user_config
        if merged_config is not None:
            call_kwargs["config"] = merged_config
        return call_kwargs

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        # Skip credential verification when a pre-built client is provided
        if self._custom_client is not None:
            return api_key

        # Bedrock supports two independent auth mechanisms: a bearer-token API key, or standard
        # AWS credentials (aws_access_key_id/aws_secret_access_key/aws_session_token, IAM roles,
        # SSO, etc). Resolve the bearer token first and short-circuit on it, since it alone is
        # sufficient: this avoids an unnecessary (and potentially slow, or erroring on an invalid
        # explicit profile_name) credential-chain lookup when a bearer token is already provided.
        api_key = api_key or os.getenv(self.ENV_API_KEY_NAME)
        if api_key is not None:
            return api_key

        # A bare boto3.Session() only resolves the *ambient* default credential chain and ignores
        # explicit credential kwargs passed to AnyLLM.create(...), which made this check fail even
        # when valid credentials were explicitly provided (see #1183).
        session = boto3.Session(**self._session_credential_kwargs)  # type: ignore[attr-defined]
        credentials = session.get_credentials()

        if credentials is None:
            raise MissingApiKeyError(provider_name=self.PROVIDER_NAME, env_var_name=self.ENV_API_KEY_NAME)

        return api_key

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        model_id = params.model_id
        if model_id.startswith("arn:") and _APPLICATION_INFERENCE_PROFILE in model_id:
            model_id = await asyncio.to_thread(self._profile_model_id, model_id, kwargs.get("timeout"))
        if is_pegasus_model(model_id):
            return await self._apegasus_completion(params, model_id, **kwargs)
        result = await asyncio.to_thread(self._completion, params, **kwargs)
        stops = _client_side_stop_sequences(params)
        if isinstance(result, ChatCompletion):
            if stops:
                result = _cut_at_stop_sequence(result, stops)
            if params.tools and params.tool_choice != "none" and _is_llama_model(model_id):
                return _recover_text_tool_call(result, {tool["function"]["name"] for tool in params.tools})
            return result
        stream = self._stream_converse(result["stream"], params.model_id, _response_id(result))
        return _cut_stream_at_stop_sequence(stream, stops) if stops else stream

    @staticmethod
    def _stream_converse(event_stream: Any, model_id: str, response_id: str) -> _ConverseAsyncStream:
        """Return the async iterator that owns ``event_stream`` and reads it off the event loop."""
        return _ConverseAsyncStream(event_stream, model_id, response_id)

    async def _apegasus_completion(
        self, params: CompletionParams, pegasus_model_id: str, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        """Send a Pegasus request to InvokeModel, since Converse rejects the Pegasus models.

        ``pegasus_model_id`` is the Pegasus model behind ``params.model_id``, which can be an
        application inference profile ARN.

        ``additionalModelRequestFields`` is merged into the body, as Converse does with it, which
        reaches the fields chat has no name for, such as Pegasus 1.5's ``start_time``. Other
        keyword arguments go to InvokeModel.
        """
        # Building a client for a new timeout loads the service model, so it runs off the event loop.
        client = await asyncio.to_thread(self._client_for_timeout, kwargs.pop("timeout", None))
        body = pegasus_body(
            params, pegasus_model_id, self.PROVIDER_NAME, kwargs.pop("additionalModelRequestFields", None)
        )
        # The request fields come last, so a forwarded argument cannot change the model or the body.
        request = {
            **kwargs,
            "modelId": params.model_id,
            "body": json.dumps(body),
            "contentType": "application/json",
            "accept": "application/json",
        }
        if params.stream:
            response = await asyncio.to_thread(client.invoke_model_with_response_stream, **request)
            return self._stream_pegasus(response["body"], params.model_id, response["ResponseMetadata"]["RequestId"])
        response = await asyncio.to_thread(client.invoke_model, **request)
        payload = await asyncio.to_thread(response["body"].read)
        return convert_pegasus_response(json.loads(payload), params.model_id, response["ResponseMetadata"]["RequestId"])

    def _profile_model_id(self, profile_arn: str, timeout: float | None) -> str:
        """Return the ID of the foundation model behind an application inference profile.

        The ARN names the profile, not its model, so ``GetInferenceProfile`` gives the answer,
        which is kept for later requests. When that call is denied, the ARN itself is the answer,
        so the request goes to Converse. The lookup honors the request's ``timeout``.
        """
        if (cached := self._profile_model_ids.get(profile_arn)) is not None:
            return cached
        with self._profile_lookup_locks_lock:
            lock = self._profile_lookup_locks.setdefault(profile_arn, threading.Lock())
        with lock:
            if (cached := self._profile_model_ids.get(profile_arn)) is not None:
                return cached
            model_id = self._look_up_profile_model_id(profile_arn, timeout)
            self._profile_model_ids[profile_arn] = model_id
            return model_id

    def _look_up_profile_model_id(self, profile_arn: str, timeout: float | None) -> str:
        try:
            profile = self._get_bedrock_control_client(timeout).get_inference_profile(
                inferenceProfileIdentifier=profile_arn
            )
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "AccessDeniedException":
                raise
            logger.warning(
                "Reading Bedrock inference profile %s was denied, so its requests go to Converse, which rejects "
                "the TwelveLabs Pegasus models. Grant bedrock:GetInferenceProfile to send Pegasus requests to "
                "InvokeModel.",
                profile_arn,
            )
            return profile_arn
        # An application inference profile routes to one model, in one or more Regions.
        return str(profile["models"][0]["modelArn"].partition("foundation-model/")[2])

    @staticmethod
    async def _stream_pegasus(event_stream: Any, model_id: str, request_id: str) -> AsyncIterator[ChatCompletionChunk]:
        """Yield the chunks of a Pegasus response stream, reading each event off the event loop."""
        events = iter(event_stream)
        # Pegasus puts its stopReason (1.5) or finishReason (1.2) on the last event, so a stream cut
        # before it is incomplete.
        started: set[int] = set()
        finished: set[int] = set()
        try:
            while (event := await asyncio.to_thread(next, events, None)) is not None:
                for chunk in convert_pegasus_stream_event(json.loads(event["chunk"]["bytes"]), model_id, request_id):
                    for choice in chunk.choices:
                        started.add(choice.index)
                        if choice.finish_reason is not None:
                            finished.add(choice.index)
                    yield chunk
            if unfinished := started - finished:
                msg = (
                    "The stream ended before the provider sent a finish_reason for choice(s) "
                    f"{sorted(unfinished)}; the response is incomplete."
                )
                raise ProviderError(msg, provider_name=BedrockProvider.PROVIDER_NAME)
        finally:
            event_stream.close()

    def _completion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | Any:
        """Return a ``ChatCompletion``, or the raw ``converse_stream`` response when ``params.stream`` is set."""
        # boto3's Converse API has no `timeout` parameter; it must be pulled out here so it
        # never reaches `converse`/`converse_stream`, and applied via a client whose connection
        # is configured with that timeout instead (see `_client_for_timeout`).
        timeout = kwargs.pop("timeout", None)
        completion_kwargs = self._convert_completion_params(params, **kwargs)
        client = self._client_for_timeout(timeout)

        if params.stream:
            return client.converse_stream(
                **completion_kwargs,
            )
        response = client.converse(**completion_kwargs)

        return self._convert_completion_response(response)

    def _client_for_timeout(self, timeout: float | None) -> Any:
        """Return a boto3 client configured for ``timeout``, building/caching one if needed.

        boto3 has no per-request timeout; connect/read timeouts are only configurable at
        client-construction time via ``botocore.config.Config``. When a custom client was
        supplied, any-llm doesn't own its construction and cannot apply the timeout, so the
        parameter is rejected the same way an ``unsupported`` provider rejects it centrally
        (see ``AnyLLM._validate_and_forward_timeout``). Dropping it instead would let the call
        run unbounded while the caller believed a deadline was in force.

        ``_completion`` runs on executor threads (via ``_acompletion``), so the cache miss path
        is locked: concurrent calls with the same not-yet-cached timeout must not each build and
        leak their own client. The cache is also bounded, since a caller deriving `timeout` from
        a remaining deadline would otherwise produce a new distinct value (and client) per call.
        """
        if self._boto_session is None:
            if timeout is not None:
                parameter_name = "timeout"
                additional_message = (
                    "A per-request 'timeout' cannot be applied to a custom client. Set "
                    "connect_timeout/read_timeout via botocore.config.Config when constructing it, "
                    "or let any-llm build the client."
                )
                raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME, additional_message)
            return self.client
        if timeout is None:
            return self.client

        with self._timeout_clients_lock:
            cached = self._timeout_clients.get(timeout)
            if cached is None:
                client_kwargs = self._with_timeout(self._bedrock_client_kwargs(self.kwargs), timeout)
                cached = self._boto_session.client("bedrock-runtime", endpoint_url=self.api_base, **client_kwargs)
                if len(self._timeout_clients) >= self._MAX_TIMEOUT_CLIENTS:
                    self._timeout_clients.pop(next(iter(self._timeout_clients)))
                self._timeout_clients[timeout] = cached
            return cached

    @staticmethod
    def _with_timeout(client_kwargs: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Add connect and read timeouts to the ``config`` of boto3 client kwargs."""
        timeout_config = Config(connect_timeout=timeout, read_timeout=timeout)
        config = client_kwargs.get("config")
        return {**client_kwargs, "config": config.merge(timeout_config) if config is not None else timeout_config}

    @classmethod
    @override
    def serves_messages_natively(cls, model: str) -> bool:
        """Claude models take Bedrock's Anthropic Messages body; every other model uses the bridge."""
        return _is_anthropic_model(model)

    @classmethod
    @override
    def supports_completion_response_format(cls, model: str) -> bool:
        """Accept schemas via Claude's forced tool, native Converse output or Pegasus."""
        return _is_anthropic_model(model) or _uses_native_output_config(model) or is_pegasus_model(model)

    @override
    async def _amessages(
        self, params: MessagesParams, **kwargs: Any
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
        """Send a Claude model's request to Bedrock as an Anthropic Messages body via InvokeModel.

        This keeps `cache_control`, thinking blocks with their signatures, and the betas Bedrock
        supports, which the Converse bridge drops. Other models, and an `output_format` that names
        a format (which Converse emulates with a forced tool call), still use the bridge. An
        `output_config` that sets only `effort` is sent natively. Extra keyword arguments go to
        InvokeModel, as they go to Converse on the bridge.
        """
        output_config = _formatless_output_config(params)
        if (params.output_format is not None and output_config is None) or not self.serves_messages_natively(
            params.model
        ):
            return await super()._amessages(_without_effort_beside_a_format(params), **kwargs)

        body = self._native_messages_body(params)
        if output_config:
            body["output_config"] = output_config
        client = await asyncio.to_thread(self._client_for_timeout, kwargs.pop("timeout", None))
        request = {
            "modelId": params.model,
            "body": json.dumps(body),
            "contentType": "application/json",
            "accept": "application/json",
            **kwargs,
        }

        if params.stream:
            response = await asyncio.to_thread(client.invoke_model_with_response_stream, **request)
            return self._stream_native_messages(response["body"])

        response = await asyncio.to_thread(self._invoke_model_json, client, request)
        return MessageResponse.model_validate(response)

    def _native_messages_body(self, params: MessagesParams) -> dict[str, Any]:
        """Build the InvokeModel body from the Messages fields Bedrock accepts for Claude."""
        if params.container is not None:
            parameter_name = "container"
            additional_message = "Bedrock does not support code execution or Agent Skills."
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME, additional_message)

        # Anthropic's service_tier values mean nothing to Bedrock, whose own tiers are a separate
        # InvokeModel parameter; the Converse bridge drops it too. `safeguards` goes with them:
        # its beta is not in the betas Bedrock accepts, so InvokeModel cannot act on the field.
        body = params.model_dump(
            exclude_none=True,
            exclude={
                "model",
                "stream",
                "betas",
                "output_format",
                "safeguards",
                "service_tier",
                "cache_control",
            },
        )
        if params.cache_control is not None:
            _place_cache_breakpoint(body, params.cache_control)
        body["anthropic_version"] = _ANTHROPIC_BEDROCK_VERSION

        requested_betas = _messages_betas(params)
        display = (params.thinking or {}).get("display")
        if display == "updates" and _THINKING_DISPLAY_UPDATES_BETA not in requested_betas:
            requested_betas.append(_THINKING_DISPLAY_UPDATES_BETA)
        elif display is not None and display not in _BEDROCK_THINKING_DISPLAYS:
            logger.debug("Sending thinking display %r as 'summarized', which Bedrock accepts", display)
            body["thinking"] = {**body["thinking"], "display": "summarized"}

        betas = []
        for beta in requested_betas:
            if beta in _BEDROCK_BETAS:
                betas.append(beta)
            else:
                logger.debug("Dropping Anthropic beta %r, which Bedrock does not support", beta)
        if betas:
            body["anthropic_beta"] = betas
        return body

    @staticmethod
    def _invoke_model_json(client: Any, request: dict[str, Any]) -> Any:
        response = client.invoke_model(**request)
        return json.loads(response["body"].read())

    @staticmethod
    async def _stream_native_messages(event_stream: Any) -> AsyncIterator[MessageStreamEvent]:
        """Yield the Anthropic stream events inside a Bedrock response stream.

        Reading the stream blocks, so each event is read off the event loop. Bedrock raises its
        error events from the read itself, so every event that arrives here is a chunk.
        """
        events = iter(event_stream)
        try:
            while (event := await asyncio.to_thread(next, events, None)) is not None:
                payload = json.loads(event["chunk"]["bytes"])
                event_model = _MESSAGE_STREAM_EVENT_TYPES.get(payload["type"])
                if event_model is not None:
                    yield event_model.model_validate(payload)
        finally:
            event_stream.close()

    @override
    async def _aimage_edit(self, params: ImageEditParams, **kwargs: Any) -> ImagesResponse:
        """Edit an image with a Stability AI image service, such as ``us.stability.stable-image-inpaint-v1:0``.

        See `stability_edit_body` for how the images, the prompt and the extra keyword arguments
        map to the service's body. InvokeModel options, such as ``guardrailIdentifier`` and
        ``guardrailVersion``, go on the request instead.
        """
        client = await asyncio.to_thread(self._client_for_timeout, kwargs.pop("timeout", None))
        invoke_options = {key: kwargs.pop(key) for key in _INVOKE_MODEL_OPTIONS & kwargs.keys()}
        # Reads the image and mask, which may be paths or file objects.
        body = await asyncio.to_thread(stability_edit_body, params, self.PROVIDER_NAME, **kwargs)
        request = {
            **invoke_options,
            "modelId": params.model_id,
            "body": json.dumps(body),
            "contentType": "application/json",
            "accept": "application/json",
        }
        response = await asyncio.to_thread(self._invoke_model_json, client, request)
        return convert_stability_response(response, body.get("output_format"), self.PROVIDER_NAME)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        logger.warning("AWS Bedrock client does not support async. Calls made with this method will be blocking.")

        loop = asyncio.get_event_loop()

        # create partial function of sync call
        call_sync_partial: Callable[[], CreateEmbeddingResponse] = functools.partial(
            self._embedding, model, inputs, **kwargs
        )

        return await loop.run_in_executor(None, call_sync_partial)

    @override
    def _embedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        encoding_format = pop_encoding_format(kwargs, self.PROVIDER_NAME)
        input_texts = [inputs] if isinstance(inputs, str) else inputs

        embedding_data = []
        total_tokens = 0

        for index, text in enumerate(input_texts):
            request_body = {"inputText": text}

            if "dimensions" in kwargs:
                request_body["dimensions"] = kwargs["dimensions"]
            if "normalize" in kwargs:
                request_body["normalize"] = kwargs["normalize"]

            response = self.client.invoke_model(modelId=model, body=json.dumps(request_body))

            response_body = json.loads(response["body"].read())

            embedding_data.append({"embedding": response_body["embedding"], "index": index})

            total_tokens += response_body.get("inputTextTokenCount", 0)

        response_data = {"embedding_data": embedding_data, "model": model, "total_tokens": total_tokens}
        return apply_encoding_format(self._convert_embedding_response(response_data), encoding_format)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        """List the model IDs this account can invoke.

        Keyword arguments are ``ListFoundationModels`` filters such as ``byProvider``.
        An inference profile is listed only when every model it routes to passes the same filters.
        For example, ``byInferenceType="ON_DEMAND"`` leaves out the profiles of profile-only models.
        """
        return await asyncio.to_thread(self._list_models, **kwargs)

    def _list_models(self, **kwargs: Any) -> Sequence[Model]:
        client = self._get_bedrock_control_client()
        foundation_models = client.list_foundation_models(**kwargs).get("modelSummaries", [])
        profiles = self._list_system_inference_profiles(client)
        if kwargs:
            matching_ids = {model["modelId"] for model in foundation_models}
            profiles = [profile for profile in profiles if self._routes_only_to(profile, matching_ids)]
        return self._convert_list_models_response(
            {"modelSummaries": foundation_models, "inferenceProfileSummaries": profiles}
        )

    @staticmethod
    def _routes_only_to(profile: dict[str, Any], model_ids: set[str]) -> bool:
        """Return whether every foundation model behind ``profile`` has one of ``model_ids``."""
        return all(model["modelArn"].partition("foundation-model/")[2] in model_ids for model in profile["models"])

    @staticmethod
    def _list_system_inference_profiles(client: Any) -> list[dict[str, Any]]:
        """Return every system-defined inference profile, or none when listing them is denied.

        Application inference profiles are left out because they are invoked by ARN, not by ID.

        NOTE: A denial is not an error, so an IAM policy that allows only ``bedrock:ListFoundationModels`` still works.
        """
        paginator = client.get_paginator("list_inference_profiles")
        try:
            return [
                profile
                for page in paginator.paginate(typeEquals="SYSTEM_DEFINED")
                for profile in page.get("inferenceProfileSummaries", [])
            ]
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "AccessDeniedException":
                raise
            logger.warning(
                "Listing Bedrock inference profiles was denied, so models that can only be invoked through an "
                "inference profile are left out. Grant bedrock:ListInferenceProfiles to include them."
            )
            return []

    def _get_bedrock_control_client(self, timeout: float | None = None) -> Any:
        """Return a ``bedrock`` control-plane client for batch and model management operations.

        Built from the same session (and, when applicable, the same bearer-token credentials)
        as the runtime client, so overrides applied at construction time aren't silently
        bypassed for model listing and batch operations. An explicit ``control_client=``
        constructor kwarg always takes precedence.

        When a custom ``client=`` was supplied (so there's no shared ``_boto_session`` to reuse),
        a fresh session is still built via ``_build_boto_session``, from the caller's explicit
        credential kwargs and with the same bearer-token scoping as the runtime client would have
        had: a bare ``boto3.Session(...)`` here would silently drop an explicit
        ``profile_name``/``botocore_session``, and would leave the bearer ``Config`` forced by
        ``_bedrock_client_kwargs`` (whenever ``api_key`` was supplied) without a matching scoped
        token provider, so the request would fall through to an ambient (or missing) token.

        A ``timeout`` sets the connect and read timeouts of the client. It cannot be applied to a
        custom ``control_client=``, so it is rejected there, as `_client_for_timeout` does.
        """
        if self._custom_control_client is not None:
            if timeout is not None:
                parameter_name = "timeout"
                additional_message = (
                    "A per-request 'timeout' cannot be applied to a custom control_client. Set "
                    "connect_timeout/read_timeout via botocore.config.Config when constructing it, "
                    "or let any-llm build the client."
                )
                raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME, additional_message)
            return self._custom_control_client
        client_kwargs = self._bedrock_client_kwargs(self.kwargs)
        if timeout is not None:
            client_kwargs = self._with_timeout(client_kwargs, timeout)
        session = self._boto_session if self._boto_session is not None else self._build_boto_session(self._api_key)
        return session.client("bedrock", **client_kwargs)

    def _get_s3_client(self) -> Any:
        """Return an ``s3`` client for reading batch output files.

        Built from the same session as the runtime client. S3 doesn't support Bedrock's bearer
        token auth, so any ``signature_version="bearer"`` (forced by us elsewhere, or present in
        a caller-supplied ``config=``) is stripped before forwarding, otherwise every S3 call
        would fail to authenticate. An explicit ``s3_client=`` constructor kwarg always takes
        precedence.

        When a custom ``client=`` was supplied (so there's no shared ``_boto_session`` to reuse), a
        fresh session is still built via ``_build_boto_session``; see ``_get_bedrock_control_client``
        for why a bare ``boto3.client(...)``/``boto3.Session(...)`` isn't used instead. The scoped
        token provider registered by ``_build_boto_session`` is harmless here since
        ``_non_bearer_client_kwargs`` already strips ``signature_version="bearer"`` for S3.
        """
        if self._custom_s3_client is not None:
            return self._custom_s3_client
        if self._boto_session is not None:
            return self._boto_session.client("s3", **self._non_bearer_client_kwargs(self.kwargs))
        return self._build_boto_session(self._api_key).client("s3", **self._non_bearer_client_kwargs(self.kwargs))

    @staticmethod
    def _non_bearer_client_kwargs(extra_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Strip a ``signature_version="bearer"`` from a caller-supplied ``config=``, if present."""
        call_kwargs = dict(extra_kwargs)
        config = call_kwargs.get("config")
        if config is not None and getattr(config, "signature_version", None) == "bearer":
            call_kwargs["config"] = config.merge(Config(signature_version=None))
        return call_kwargs

    @override
    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch inference job on AWS Bedrock.

        ``input_file_path`` must be an S3 URI (e.g. ``s3://bucket/input.jsonl``).
        The JSONL file should use the Bedrock Converse API request format.

        Required keyword arguments:
            role_arn: IAM role ARN that grants Bedrock permission to run the job.
            output_s3_uri: S3 URI where Bedrock will write the results.

        Optional keyword arguments:
            job_name: Human-readable name for the job (auto-generated if omitted).
            model_id: The Bedrock model ID to use. Required by the Bedrock API.
        """
        role_arn: str | None = kwargs.pop("role_arn", None)
        output_s3_uri: str | None = kwargs.pop("output_s3_uri", None)
        job_name: str | None = kwargs.pop("job_name", None)
        model_id: str | None = kwargs.pop("model_id", None)

        if not role_arn:
            msg = "Bedrock batch requires 'role_arn' to be passed as a keyword argument."
            raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
        if not output_s3_uri:
            msg = "Bedrock batch requires 'output_s3_uri' to be passed as a keyword argument."
            raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
        if not model_id:
            msg = "Bedrock batch requires 'model_id' to be passed as a keyword argument."
            raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)

        _parse_s3_uri(input_file_path)
        _parse_s3_uri(output_s3_uri)

        if job_name is None:
            import uuid

            job_name = f"any-llm-batch-{uuid.uuid4().hex[:8]}"

        create_kwargs: dict[str, Any] = {
            "jobName": job_name,
            "roleArn": role_arn,
            "modelId": model_id,
            "inputDataConfig": {"s3InputDataConfig": {"s3Uri": input_file_path}},
            "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": output_s3_uri}},
            "modelInvocationType": "Converse",
        }

        if metadata:
            create_kwargs["tags"] = [{"key": k, "value": v} for k, v in metadata.items()]

        bedrock_control = self._get_bedrock_control_client()
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, functools.partial(bedrock_control.create_model_invocation_job, **create_kwargs)
        )

        job_arn = response["jobArn"]
        job_response = await loop.run_in_executor(
            None, functools.partial(bedrock_control.get_model_invocation_job, jobIdentifier=job_arn)
        )
        return _convert_bedrock_job_to_openai_batch(job_response)

    @override
    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch inference job from AWS Bedrock."""
        bedrock_control = self._get_bedrock_control_client()
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, functools.partial(bedrock_control.get_model_invocation_job, jobIdentifier=batch_id)
        )
        return _convert_bedrock_job_to_openai_batch(response)

    @override
    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Stop a batch inference job on AWS Bedrock."""
        bedrock_control = self._get_bedrock_control_client()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, functools.partial(bedrock_control.stop_model_invocation_job, jobIdentifier=batch_id)
        )
        response = await loop.run_in_executor(
            None, functools.partial(bedrock_control.get_model_invocation_job, jobIdentifier=batch_id)
        )
        return _convert_bedrock_job_to_openai_batch(response)

    @override
    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch inference jobs on AWS Bedrock."""
        list_kwargs: dict[str, Any] = {}
        if after:
            list_kwargs["nextToken"] = after
        if limit:
            list_kwargs["maxResults"] = limit

        bedrock_control = self._get_bedrock_control_client()
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, functools.partial(bedrock_control.list_model_invocation_jobs, **list_kwargs)
        )

        summaries = response.get("invocationJobSummaries", [])
        return [_convert_bedrock_job_to_openai_batch(s) for s in summaries]

    @override
    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch inference job from AWS Bedrock.

        Reads the output JSONL file from the S3 location specified in the job
        configuration.
        """
        bedrock_control = self._get_bedrock_control_client()
        loop = asyncio.get_event_loop()
        job = await loop.run_in_executor(
            None, functools.partial(bedrock_control.get_model_invocation_job, jobIdentifier=batch_id)
        )

        status = job.get("status", "")
        if status not in ("Completed", "PartiallyCompleted"):
            openai_batch = _convert_bedrock_job_to_openai_batch(job)
            raise BatchNotCompleteError(
                batch_id=batch_id,
                status=openai_batch.status or "unknown",
                provider_name=self.PROVIDER_NAME,
            )

        output_s3_uri = job.get("outputDataConfig", {}).get("s3OutputDataConfig", {}).get("s3Uri", "")
        input_s3_uri = job.get("inputDataConfig", {}).get("s3InputDataConfig", {}).get("s3Uri", "")

        _, input_key = _parse_s3_uri(input_s3_uri)
        input_filename = input_key.rsplit("/", maxsplit=1)[-1]
        output_bucket, output_key_prefix = _parse_s3_uri(output_s3_uri)
        if not output_key_prefix.endswith("/"):
            output_key_prefix += "/"

        job_arn = job.get("jobArn", "")
        job_id = job_arn.rsplit("/", maxsplit=1)[-1] if "/" in job_arn else job_arn
        output_key = f"{output_key_prefix}{job_id}/{input_filename}.out"

        s3_client = self._get_s3_client()
        s3_response = await loop.run_in_executor(
            None, functools.partial(s3_client.get_object, Bucket=output_bucket, Key=output_key)
        )
        body_bytes: bytes = await loop.run_in_executor(None, s3_response["Body"].read)
        output_lines = body_bytes.decode("utf-8").strip().split("\n")
        return _convert_bedrock_batch_output_to_result(output_lines)
