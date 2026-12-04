"""Keep credential headers on the origin they were sent to.

httpx and httpx2 drop ``Authorization`` from a redirect that leaves the origin, and nothing else. A provider
that authenticates with another header (``x-api-key``, ``x-goog-api-key``) would hand its key to whichever
host the redirect names, so the hooks here remove those headers under the same rule.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import httpx

# A redirect request is built from the extensions of the request it follows, so a value stored on
# the first request reaches every hop.
_ORIGIN_EXTENSION = "any_llm.redirect_origin"
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
    return url.scheme, url.host, url.port or _DEFAULT_PORTS.get(url.scheme)


def _left_origin(request: httpx.Request) -> bool:
    first: httpx.URL = request.extensions.setdefault(_ORIGIN_EXTENSION, request.url)
    start, current = _origin(first), _origin(request.url)
    if start == current:
        return False
    # httpx keeps Authorization on a plain HTTP to HTTPS upgrade of the same host.
    return not (start == ("http", first.host, 80) and current == ("https", first.host, 443))


def _strip(request: httpx.Request, headers: tuple[str, ...]) -> None:
    if not _left_origin(request):
        return
    for header in headers:
        request.headers.pop(header, None)


@cache
def request_hook(*headers: str) -> Callable[[httpx.Request], None]:
    """Return the request hook for a sync client that removes ``headers`` from a cross-origin redirect.

    One hook exists per set of headers, so a caller can tell whether a client already has it.
    """

    def hook(request: httpx.Request) -> None:
        _strip(request, headers)

    return hook


@cache
def async_request_hook(*headers: str) -> Callable[[httpx.Request], Coroutine[Any, Any, None]]:
    """Return the request hook for an async client that removes ``headers`` from a cross-origin redirect."""

    async def hook(request: httpx.Request) -> None:
        _strip(request, headers)

    return hook


def with_request_hook(client_args: dict[str, Any] | None, hook: Callable[..., Any]) -> dict[str, Any]:
    """Return a copy of httpx client arguments whose ``event_hooks`` also run ``hook`` on each request."""
    args = dict(client_args or {})
    event_hooks = {event: list(hooks) for event, hooks in (args.get("event_hooks") or {}).items()}
    event_hooks.setdefault("request", []).append(hook)
    args["event_hooks"] = event_hooks
    return args


def strip_headers_on_redirect(client: Any, *headers: str) -> None:
    """Make an httpx or httpx2 ``AsyncClient`` drop ``headers`` when a redirect leaves the origin.

    Safe to call again on the same client, which matters when a caller shares one client
    between providers.
    """
    hook = async_request_hook(*headers)
    hooks = client.event_hooks["request"]
    if hook not in hooks:
        hooks.append(hook)
