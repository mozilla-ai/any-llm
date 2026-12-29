from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import UnsupportedParameterError
from any_llm.utils.streaming import raise_on_incomplete_stream
from any_llm.utils.structured_output import get_json_schema
from any_llm.utils.token_limit import resolve_output_token_limit

MISSING_PACKAGES_ERROR = None
try:
    from xai_sdk import AsyncClient as XaiAsyncClient
    from xai_sdk.chat import Chunk as XaiChunk
    from xai_sdk.chat import Response as XaiResponse
    from xai_sdk.chat import assistant, developer, required_tool, system, tool_result, user
    from xai_sdk.proto import chat_pb2

    from .utils import (
        _convert_models_list,
        _convert_openai_tools_to_xai_tools,
        _convert_xai_chunk_to_anyllm_chunk,
        _convert_xai_completion_to_anyllm_response,
    )

except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model


def _close_client(client: XaiAsyncClient) -> None:
    """Release the grpc sockets held by a client whose event loop has already closed.

    XaiAsyncClient.close() is a coroutine and its channels belong to a loop that is gone, so
    there is nothing left to await it on; the cygrpc channel underneath is what actually
    holds the socket and closes synchronously. Cleanup must never break a request, so if
    either library moves these internals this degrades to the previous behavior, an idle
    socket held until the process exits, rather than raising.
    """
    for channel in (client._api_channel, client._management_channel):
        with contextlib.suppress(Exception):
            channel._channel.close()  # type: ignore[union-attr]


def _text_parts(content: str | list[Any], role: str) -> list[str]:
    """Return the text of a message given as a string or as OpenAI text parts.

    The Messages bridge always sends content as a list of parts, which the xAI SDK
    cannot take as is.
    """
    if isinstance(content, str):
        return [content]
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) for part in content
    ):
        return [part["text"] for part in content]
    msg = "messages"
    raise UnsupportedParameterError(msg, "xai", f"xAI accepts text content only, in a '{role}' message.")


class XaiProvider(AnyLLM):
    API_BASE = "https://api.x.ai/v1"
    ENV_API_KEY_NAME = "XAI_API_KEY"
    ENV_API_BASE_NAME = "XAI_API_BASE"
    PROVIDER_NAME = "xai"
    PROVIDER_DOCUMENTATION_URL = "https://x.ai/"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = False
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_RESPONSES = False
    SUPPORTS_EMBEDDING = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_RERANK = False

    # The xAI SDK sets timeouts on the gRPC client, not per request, so a per-request `timeout`
    # cannot be honored.
    TIMEOUT_SUPPORT = "unsupported"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for xAI API."""
        # xAI does not support providing reasoning effort.
        # stream_options is an OpenAI-only knob (the Messages bridge sets it to
        # request streaming usage); the xAI SDK rejects it, so drop it here.
        converted_params = params.model_dump(
            exclude_none=True,
            exclude={
                "model_id",
                "messages",
                "stream",
                "stream_options",
                "response_format",
                "tools",
                "tool_choice",
                "max_tokens",
                "max_completion_tokens",
            },
        )
        # `chat.create` only knows `max_tokens`, so the OpenAI name is mapped onto it.
        if (limit := resolve_output_token_limit(params)) is not None:
            converted_params["max_tokens"] = limit
        if converted_params.get("reasoning_effort") in ("auto", "none"):
            converted_params.pop("reasoning_effort")
        # The SDK takes `stop` as a sequence of strings, so a bare string would become one stop per character.
        if isinstance(converted_params.get("stop"), str):
            converted_params["stop"] = [converted_params["stop"]]
        converted_params.update(kwargs)

        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert xAI response to OpenAI format."""
        return _convert_xai_completion_to_anyllm_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert xAI chunk response to OpenAI format."""
        return _convert_xai_chunk_to_anyllm_chunk(response)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for xAI."""
        msg = "xAI does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert xAI embedding response to OpenAI format."""
        msg = "xAI does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert xAI list models response to OpenAI format."""
        return _convert_models_list(response)

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        if api_base and "api_host" not in kwargs:
            # The SDK takes a grpc host (optionally host:port), not a URL.
            parsed = urlparse(api_base if "://" in api_base else f"//{api_base}")
            if parsed.netloc:
                kwargs["api_host"] = parsed.netloc
        # The xAI SDK builds its grpc.aio channels eagerly, and grpc binds a channel to
        # whatever event loop is current in the constructing thread. A provider is built on
        # the caller's thread, while its requests run somewhere else: on the sync API's runner
        # loop (see any_llm.utils.aio), or on whichever loop an async caller is using. A client
        # built here would belong to neither, and every call would fail with "attached to a
        # different loop". Defer construction instead, keyed by loop, so the channel always
        # belongs to the loop that will use it.
        self._client_kwargs: dict[str, Any] = {"api_key": api_key, **kwargs}
        self._clients_by_loop: dict[asyncio.AbstractEventLoop, XaiAsyncClient] = {}

    @override
    def _owned_clients(self) -> list[object]:
        # Called from aclose(), so a loop is running. A client can only be awaited closed on its
        # own loop; clients of loops that already closed are released synchronously instead.
        self._discard_clients_for_closed_loops()
        client = self._clients_by_loop.get(asyncio.get_running_loop())
        return [] if client is None else [client]

    @override
    async def aclose(self) -> None:
        await super().aclose()
        # Forget the client only once it closed, so a failed close can be retried.
        self._clients_by_loop.pop(asyncio.get_running_loop(), None)

    @property
    def client(self) -> XaiAsyncClient:
        """The xAI client for the running event loop, built on first use.

        Accessing this outside of async code raises: the grpc channel underneath can only
        be driven by the loop it was created on, so there is no correct client to hand back
        when no loop is running.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            msg = (
                "XaiProvider.client is bound to the running event loop, so it is only available from async code. "
                "Use the sync API (completion, list_models) or await the async one instead of touching the client."
            )
            raise RuntimeError(msg) from exc

        self._discard_clients_for_closed_loops()

        client = self._clients_by_loop.get(loop)
        if client is None:
            client = XaiAsyncClient(**self._client_kwargs)
            self._clients_by_loop[loop] = client
        return client

    def _discard_clients_for_closed_loops(self) -> None:
        """Drop clients whose loop has been closed, releasing their grpc socket.

        Sync calls share one long-lived loop, but its nested cases still run on a private loop
        that closes afterwards, and an async caller can close its own loop at any time. A
        closed loop can never serve another request, so its client is dead weight holding a
        socket open.
        """
        for loop in [loop for loop in self._clients_by_loop if loop.is_closed()]:
            _close_client(self._clients_by_loop.pop(loop))

    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        xai_messages = []
        for message in params.messages:
            if message["role"] == "user":
                xai_messages.append(user(*_text_parts(message["content"], "user")))
            elif message["role"] == "assistant":
                content = message.get("content")
                xai_message = (
                    assistant(*_text_parts(content, "assistant"))
                    if content is not None
                    else chat_pb2.Message(role=chat_pb2.ROLE_ASSISTANT)
                )
                for tool_call in message.get("tool_calls") or []:
                    function = tool_call["function"]
                    arguments = function.get("arguments")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments or {})
                    xai_message.tool_calls.append(
                        chat_pb2.ToolCall(
                            id=tool_call["id"],
                            type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
                            function=chat_pb2.FunctionCall(
                                name=function["name"],
                                arguments=arguments,
                            ),
                        )
                    )
                xai_messages.append(xai_message)
            elif message["role"] == "system":
                xai_messages.append(system(*_text_parts(message["content"], "system")))
            elif message["role"] == "developer":
                xai_messages.append(developer(*_text_parts(message["content"], "developer")))
            elif message["role"] == "tool":
                # A tool that returned nothing can have None content, which is sent as an empty result.
                content = message["content"]
                result = "\n".join(_text_parts("" if content is None else content, "tool"))
                xai_messages.append(tool_result(result, tool_call_id=message.get("tool_call_id")))
        if params.tools is not None:
            kwargs["tools"] = _convert_openai_tools_to_xai_tools(params.tools)

        tool_choice = params.tool_choice
        if isinstance(tool_choice, dict):
            fn = tool_choice.get("function") if tool_choice.get("type") == "function" else None
            name = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(name, str) and name:
                kwargs["tool_choice"] = required_tool(name)
        elif tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        completion_kwargs = self._convert_completion_params(params, **kwargs)

        # For plain dataclasses, pass JSON schema via response_format on create()
        # since xAI's parse() only supports Pydantic BaseModel.
        response_format_pb = None
        if params.response_format is not None and dataclasses.is_dataclass(params.response_format):
            response_format_pb = chat_pb2.ResponseFormat(
                format_type=chat_pb2.FORMAT_TYPE_JSON_SCHEMA,
                schema=json.dumps(get_json_schema(params.response_format)),
            )
        elif params.response_format is not None and isinstance(params.response_format, dict):
            rf = params.response_format
            if rf.get("type") == "json_schema":
                json_schema = rf.get("json_schema", {})
                schema = json_schema.get("schema", {})
                response_format_pb = chat_pb2.ResponseFormat(
                    format_type=chat_pb2.FORMAT_TYPE_JSON_SCHEMA,
                    schema=json.dumps(schema),
                )
            elif rf.get("type") == "json_object":
                response_format_pb = chat_pb2.ResponseFormat(
                    format_type=chat_pb2.FORMAT_TYPE_JSON_OBJECT,
                )

        chat = self.client.chat.create(
            model=params.model_id,
            messages=xai_messages,
            response_format=response_format_pb,
            **completion_kwargs,
        )
        if params.stream:
            if params.response_format:
                err_msg = "Response format is not supported for streaming"
                raise ValueError(err_msg)
            stream_iter: AsyncIterator[tuple[XaiResponse, XaiChunk]] = chat.stream()

            async def _stream() -> AsyncIterator[ChatCompletionChunk]:
                async for _, chunk in stream_iter:
                    yield self._convert_completion_chunk_response(chunk)

            return raise_on_incomplete_stream(_stream(), self.PROVIDER_NAME)

        if params.response_format is not None and not response_format_pb:
            response, _ = await chat.parse(shape=params.response_format)  # type: ignore[arg-type]
        else:
            response = await chat.sample()

        return self._convert_completion_response(response)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        models_list = await self.client.models.list_language_models()
        return self._convert_list_models_response(models_list)
