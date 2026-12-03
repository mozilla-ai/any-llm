from types import ModuleType
from typing import Any

import httpx
import httpx2
import pytest

from any_llm.utils.redirects import (
    async_request_hook,
    request_hook,
    strip_headers_on_redirect,
    with_request_hook,
)

HEADERS = {"x-api-key": "secret", "x-other": "kept"}


def redirecting_handler(lib: ModuleType, target: str, seen: list[Any]) -> Any:
    def handler(request: Any) -> Any:
        seen.append(request)
        if len(seen) == 1:
            return lib.Response(307, headers={"location": target})
        return lib.Response(200)

    return handler


@pytest.mark.parametrize("lib", [httpx, httpx2])
@pytest.mark.parametrize(
    ("start", "target", "key_arrives"),
    [
        ("https://api.example.com/v1", "https://other.example.net/v1", False),
        ("https://api.example.com/v1", "https://api.example.com:8443/v1", False),
        ("https://api.example.com/v1", "http://api.example.com/v1", False),
        ("http://api.example.com:8080/v1", "https://api.example.com/v1", False),
        ("https://api.example.com/v1", "https://api.example.com/v2", True),
        ("https://api.example.com/v1", "https://api.example.com:443/v2", True),
        ("http://api.example.com/v1", "https://api.example.com/v1", True),
    ],
)
@pytest.mark.asyncio
async def test_async_client_drops_headers_only_when_a_redirect_leaves_the_origin(
    lib: ModuleType, start: str, target: str, key_arrives: bool
) -> None:
    seen: list[Any] = []
    transport = lib.MockTransport(redirecting_handler(lib, target, seen))
    async with lib.AsyncClient(transport=transport, follow_redirects=True) as client:
        strip_headers_on_redirect(client, "x-api-key")
        await client.post(start, headers=HEADERS)

    first, second = seen
    assert first.headers["x-api-key"] == "secret"
    assert ("x-api-key" in second.headers) is key_arrives
    assert second.headers["x-other"] == "kept"


@pytest.mark.parametrize("lib", [httpx, httpx2])
def test_sync_client_drops_headers_when_a_redirect_leaves_the_origin(lib: ModuleType) -> None:
    seen: list[Any] = []
    transport = lib.MockTransport(redirecting_handler(lib, "https://other.example.net/v1", seen))
    client_args = with_request_hook(None, request_hook("x-api-key"))
    with lib.Client(transport=transport, follow_redirects=True, **client_args) as client:
        client.post("https://api.example.com/v1", headers=HEADERS)

    first, second = seen
    assert first.headers["x-api-key"] == "secret"
    assert "x-api-key" not in second.headers


@pytest.mark.asyncio
async def test_headers_stay_dropped_when_a_later_redirect_returns_to_the_origin() -> None:
    hops = iter(["https://other.example.net/v1", "https://api.example.com/v2"])
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        location = next(hops, None)
        return httpx.Response(307, headers={"location": location}) if location else httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        strip_headers_on_redirect(client, "x-api-key")
        await client.post("https://api.example.com/v1", headers=HEADERS)

    assert ["x-api-key" in request.headers for request in seen] == [True, False, False]


@pytest.mark.asyncio
async def test_strip_headers_on_redirect_adds_its_hook_once() -> None:
    async with httpx.AsyncClient() as client:
        strip_headers_on_redirect(client, "x-api-key")
        strip_headers_on_redirect(client, "x-api-key")

        assert client.event_hooks["request"] == [async_request_hook("x-api-key")]


def test_with_request_hook_keeps_existing_arguments_without_mutating_them() -> None:
    def existing(request: httpx.Request) -> None:
        return None

    hook = request_hook("x-api-key")
    client_args = {"trust_env": False, "event_hooks": {"request": [existing], "response": [existing]}}

    result = with_request_hook(client_args, hook)

    assert result == {"trust_env": False, "event_hooks": {"request": [existing, hook], "response": [existing]}}
    assert client_args == {"trust_env": False, "event_hooks": {"request": [existing], "response": [existing]}}
