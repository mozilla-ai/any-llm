"""Read-only Streamable HTTP MCP discovery example against a public zero-auth server.

Demonstrates the MCP 2025-03-26 Streamable HTTP lifecycle (`initialize`,
`notifications/initialized`, and paginated `tools/list`) against the hosted
public `battle.training` MCP server without requiring an API key, filtering
strictly to read-only arena scouting tools.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
PROTOCOL_VERSION = "2025-03-26"
ALLOWED_SCHEMES = frozenset({"http", "https"})
READ_ONLY_SCOUTING_TOOLS = frozenset(
    {
        "list_ladders",
        "get_ladder",
        "get_rules",
        "get_bot",
        "get_standings",
    }
)


class StreamableHttpMcpError(RuntimeError):
    """Raised when a Streamable HTTP MCP handshake or tool listing fails."""

    @classmethod
    def invalid_scheme(cls, scheme: str) -> StreamableHttpMcpError:
        """Build an error for unsupported URL schemes."""
        msg = f"Unsupported MCP URL scheme: {scheme!r}"
        return cls(msg)

    @classmethod
    def empty_body(cls, expected_id: int | str) -> StreamableHttpMcpError:
        """Build an error when a JSON-RPC request receives an empty HTTP body."""
        msg = f"Empty HTTP body for JSON-RPC request id={expected_id!r}"
        return cls(msg)

    @classmethod
    def missing_sse_id(cls, expected_id: int | str) -> StreamableHttpMcpError:
        """Build an error when an SSE stream omits the matching response id."""
        msg = f"SSE stream contained no JSON-RPC response matching id={expected_id!r}"
        return cls(msg)

    @classmethod
    def mismatched_id(cls, expected_id: int | str) -> StreamableHttpMcpError:
        """Build an error when a JSON response id does not match the request."""
        msg = f"MCP response did not match request id={expected_id!r}"
        return cls(msg)

    @classmethod
    def http_status(cls, code: int, method: Any) -> StreamableHttpMcpError:
        """Build an error for non-2xx HTTP status codes."""
        msg = f"MCP HTTP {code} calling {method}"
        return cls(msg)

    @classmethod
    def transport(cls, reason: Any) -> StreamableHttpMcpError:
        """Build an error for transport-level failures."""
        msg = f"MCP transport error: {reason}"
        return cls(msg)

    @classmethod
    def rpc_fault(cls, err: Any) -> StreamableHttpMcpError:
        """Build an error when the JSON-RPC response carries an error object."""
        msg = f"MCP JSON-RPC error: {err}"
        return cls(msg)

    @classmethod
    def duplicate_cursor(cls, cursor: str) -> StreamableHttpMcpError:
        """Build an error when pagination repeats a cursor."""
        msg = f"Duplicate pagination cursor returned by server: {cursor!r}"
        return cls(msg)


def _validate_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise StreamableHttpMcpError.invalid_scheme(parsed.scheme)


def _is_matching_jsonrpc_response(
    candidate: Any,
    expected_id: int | str,
) -> bool:
    return (
        isinstance(candidate, dict)
        and candidate.get("id") == expected_id
        and ("result" in candidate or "error" in candidate)
    )


def _decode_mcp_frame(
    raw_body: str,
    content_type: str,
    expected_id: int | str,
) -> dict[str, Any]:
    if not raw_body.strip():
        raise StreamableHttpMcpError.empty_body(expected_id)

    if "text/event-stream" in content_type.lower():
        normalized = raw_body.replace("\r\n", "\n").replace("\r", "\n")
        for block in re.split(r"\n\n+", normalized):
            data_lines = [
                line[5:].lstrip()
                for line in block.split("\n")
                if line and not line.startswith(":") and line.startswith("data:")
            ]
            payload = "\n".join(data_lines).strip()
            if not payload:
                continue
            parsed = json.loads(payload)
            if _is_matching_jsonrpc_response(parsed, expected_id):
                return parsed
        raise StreamableHttpMcpError.missing_sse_id(expected_id)

    parsed = json.loads(raw_body)
    if not _is_matching_jsonrpc_response(parsed, expected_id):
        raise StreamableHttpMcpError.mismatched_id(expected_id)
    return parsed


def _extract_session_id(headers: Any) -> str | None:
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        val = getter("Mcp-Session-Id") or getter("mcp-session-id")
        if isinstance(val, str) and val.strip():
            return val.strip()
    if isinstance(headers, dict):
        for key, val in headers.items():
            if key.lower() == "mcp-session-id" and isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _build_headers(
    protocol_version: str,
    session_id: str | None = None,
) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": protocol_version,
        "User-Agent": "mcp-readonly-discovery-example/1.0",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    return headers


def _post_jsonrpc_request(
    url: str,
    payload: dict[str, Any],
    timeout_seconds: float = 15.0,
    *,
    protocol_version: str = PROTOCOL_VERSION,
    session_id: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    _validate_http_url(url)
    expected_id: int | str = payload["id"]
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=body_bytes,
        headers=_build_headers(protocol_version, session_id),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:  # noqa: S310
            content_type = resp.headers.get("Content-Type", "application/json")
            raw_body = resp.read().decode("utf-8")
            resp_session_id = _extract_session_id(resp.headers) or session_id
    except urllib.error.HTTPError as exc:
        raise StreamableHttpMcpError.http_status(exc.code, payload.get("method")) from exc
    except urllib.error.URLError as exc:
        raise StreamableHttpMcpError.transport(exc.reason) from exc

    decoded = _decode_mcp_frame(raw_body, content_type, expected_id)
    if "error" in decoded and decoded["error"] is not None:
        raise StreamableHttpMcpError.rpc_fault(decoded["error"])
    return decoded, resp_session_id


def _post_jsonrpc_notification(
    url: str,
    payload: dict[str, Any],
    timeout_seconds: float = 15.0,
    *,
    protocol_version: str = PROTOCOL_VERSION,
    session_id: str | None = None,
) -> None:
    _validate_http_url(url)
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=body_bytes,
        headers=_build_headers(protocol_version, session_id),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:  # noqa: S310
            _ = resp.read()
    except urllib.error.HTTPError as exc:
        raise StreamableHttpMcpError.http_status(exc.code, payload.get("method")) from exc
    except urllib.error.URLError as exc:
        raise StreamableHttpMcpError.transport(exc.reason) from exc


def discover_readonly_scouting_tools(
    url: str = DEFAULT_MCP_URL,
    timeout_seconds: float = 15.0,
    max_pages: int = 10,
) -> dict[str, Any]:
    """Perform MCP initialize, notifications/initialized, and paginated tools/list."""
    init_res, session_id = _post_jsonrpc_request(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "readonly-mcp-scouting-example",
                    "version": "1.0.0",
                },
            },
        },
        timeout_seconds=timeout_seconds,
        protocol_version=PROTOCOL_VERSION,
    )
    init_result = init_res.get("result") or {}
    server_info = init_result.get("serverInfo") or {}
    negotiated_version = str(init_result.get("protocolVersion") or PROTOCOL_VERSION)

    _post_jsonrpc_notification(
        url,
        {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        },
        timeout_seconds=timeout_seconds,
        protocol_version=negotiated_version,
        session_id=session_id,
    )

    all_tools: list[dict[str, Any]] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    req_id = 2
    for _ in range(max_pages):
        params: dict[str, Any] = {"cursor": cursor} if cursor else {}
        page, session_id = _post_jsonrpc_request(
            url,
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/list",
                "params": params,
            },
            timeout_seconds=timeout_seconds,
            protocol_version=negotiated_version,
            session_id=session_id,
        )
        req_id += 1
        result = page.get("result") or {}
        tools = result.get("tools") or []
        if isinstance(tools, list):
            all_tools.extend(t for t in tools if isinstance(t, dict))
        next_cursor = result.get("nextCursor")
        if not next_cursor or not isinstance(next_cursor, str):
            break
        if next_cursor in seen_cursors:
            raise StreamableHttpMcpError.duplicate_cursor(next_cursor)
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    readonly_tools = [
        {
            "name": str(t.get("name", "")),
            "description": str(t.get("description", "")).strip(),
            "required_inputs": list((t.get("inputSchema") or {}).get("required") or []),
        }
        for t in all_tools
        if t.get("name") in READ_ONLY_SCOUTING_TOOLS
    ]

    return {
        "endpoint": url,
        "server_name": str(server_info.get("name", "unknown")),
        "server_version": str(server_info.get("version", "unknown")),
        "protocol_version": negotiated_version,
        "total_tools_advertised": len(all_tools),
        "read_only_count": len(readonly_tools),
        "read_only_tools": readonly_tools,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entrypoint for read-only MCP tool discovery."""
    parser = argparse.ArgumentParser(description="Discover read-only tools from a public Streamable HTTP MCP server.")
    parser.add_argument("--url", default=DEFAULT_MCP_URL, help="MCP HTTP endpoint URL")
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-request timeout in seconds",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON summary",
    )
    args = parser.parse_args(argv)

    summary = discover_readonly_scouting_tools(
        url=args.url,
        timeout_seconds=args.timeout,
    )
    if args.as_json:
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"Connected to {summary['server_name']} v{summary['server_version']} "
            f"({summary['read_only_count']}/{summary['total_tools_advertised']} read-only tools):\n"
        )
        for tool in summary["read_only_tools"]:
            req = ", ".join(tool["required_inputs"]) or "none"
            sys.stdout.write(f"  - {tool['name']} (required: {req})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
