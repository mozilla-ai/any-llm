from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from any_llm.types.batch import BatchResultError, BatchResultItem

if TYPE_CHECKING:
    from collections.abc import Callable

    from any_llm.types.completion import ChatCompletion


def _error_payload(entry: dict[str, Any]) -> Any:
    """Return the error a failed batch line carries.

    A request the provider never ran (expired, malformed) has a top-level ``error``. A request it
    rejected has ``error: null`` and the usual HTTP error in ``response.body``, which Mistral sends
    as a JSON string.
    """
    if entry.get("error"):
        return entry["error"]
    body = (entry.get("response") or {}).get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            return body
    if isinstance(body, dict) and body.get("error"):
        return body["error"]
    return body


def _parse_batch_error(entry: dict[str, Any]) -> BatchResultError:
    status_code = (entry.get("response") or {}).get("status_code")
    code: Any = None
    message: Any = _error_payload(entry)
    if isinstance(message, dict):
        code = message.get("code") or message.get("type")
        message = message.get("message") or message.get("detail") or message
    if not message:
        message = "Unexpected response format"
    return BatchResultError(
        code=str(code or status_code or "unknown"),
        message=message if isinstance(message, str) else json.dumps(message),
    )


def parse_batch_results(text: str, convert_body: Callable[[dict[str, Any]], ChatCompletion]) -> list[BatchResultItem]:
    """Parse the JSONL of a batch output or error file, one item per request."""
    results: list[BatchResultItem] = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        entry = json.loads(line)
        item = BatchResultItem(custom_id=entry["custom_id"])
        response = entry.get("response") or {}
        if response.get("status_code") == 200:
            item.result = convert_body(response["body"])
        else:
            item.error = _parse_batch_error(entry)
        results.append(item)
    return results
