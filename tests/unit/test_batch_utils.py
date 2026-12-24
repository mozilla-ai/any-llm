import json
from typing import Any

import pytest

from any_llm.types.batch import BatchResultError
from any_llm.types.completion import ChatCompletion
from any_llm.utils.batch import parse_batch_results


def _parse_error(line: dict[str, Any]) -> BatchResultError | None:
    (item,) = parse_batch_results(json.dumps({"custom_id": "req-1", **line}), lambda body: ChatCompletion(**body))
    assert item.result is None
    return item.error


@pytest.mark.parametrize(
    ("line", "code", "message"),
    [
        ({"error": {"code": "batch_expired", "message": "Too late"}}, "batch_expired", "Too late"),
        ({"error": "slow down"}, "unknown", "slow down"),
        ({"response": {"status_code": 429, "body": {"error": {"message": "slow down"}}}}, "429", "slow down"),
        ({"response": {"status_code": 500, "body": "upstream failure"}}, "500", "upstream failure"),
        ({"response": {"status_code": 422, "body": {"detail": [{"msg": "bad"}]}}}, "422", '[{"msg": "bad"}]'),
        ({"response": {"status_code": 500, "body": None}}, "500", "Unexpected response format"),
        ({}, "unknown", "Unexpected response format"),
    ],
    ids=["top-level", "string-error", "status-as-code", "plain-text-body", "detail-list", "no-body", "no-details"],
)
def test_parse_batch_results_error_shapes(line: dict[str, Any], code: str, message: str) -> None:
    assert _parse_error(line) == BatchResultError(code=code, message=message)
