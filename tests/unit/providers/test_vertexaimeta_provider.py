import json
from typing import Any
from unittest.mock import Mock, patch

import httpx2 as httpx
import pytest

from any_llm.exceptions import MissingApiKeyError
from any_llm.providers.vertexaimeta.vertexaimeta import VertexaimetaProvider

_RESPONSES_RESPONSE = {
    "id": "resp-test",
    "object": "response",
    "created_at": 1,
    "model": "meta/muse-ember-1.1",
    "output": [
        {
            "id": "msg-test",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello", "annotations": []}],
        }
    ],
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}


@pytest.fixture(autouse=True)
def clear_google_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "VERTEXAI_META_API_BASE"):
        monkeypatch.delenv(name, raising=False)


def _credentials(tokens: list[str]) -> Mock:
    """ADC credentials that start without a token and take the next of `tokens` at each refresh."""
    credentials = Mock(valid=False, token=None)

    def refresh(_request: object) -> None:
        credentials.token = tokens.pop(0)
        credentials.valid = True

    credentials.refresh.side_effect = refresh
    return credentials


def _provider(requests: list[httpx.Request], **kwargs: Any) -> VertexaimetaProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_RESPONSES_RESPONSE)

    return VertexaimetaProvider(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kwargs)


@pytest.mark.asyncio
async def test_responses_go_to_the_meta_publisher_endpoint_with_an_adc_token() -> None:
    requests: list[httpx.Request] = []
    credentials = _credentials(["token-1"])
    provider = _provider(requests, project_id="test-project", region="global")
    with patch("google.auth.default", return_value=(credentials, "adc-project")) as default:
        await provider.aresponses("muse-ember-1.1", "Hello")
        await provider.aresponses("muse-ember-1.1", "Hello again")
    await provider.client.close()

    assert [str(r.url) for r in requests] == [
        "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/publishers/meta/v1/responses"
    ] * 2
    assert [r.headers["authorization"] for r in requests] == ["Bearer token-1"] * 2
    assert json.loads(requests[0].content)["model"] == "muse-ember-1.1"
    default.assert_called_once_with(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_an_expired_token_is_refreshed_before_the_request() -> None:
    requests: list[httpx.Request] = []
    credentials = _credentials(["token-1", "token-2"])
    provider = _provider(requests, project_id="test-project")
    with patch("google.auth.default", return_value=(credentials, None)):
        await provider.aresponses("muse-ember-1.1", "Hello")
        credentials.valid = False
        await provider.aresponses("muse-ember-1.1", "Hello again")
    await provider.client.close()

    assert [r.headers["authorization"] for r in requests] == ["Bearer token-1", "Bearer token-2"]


@pytest.mark.asyncio
async def test_a_given_api_key_is_sent_as_the_bearer_without_adc() -> None:
    requests: list[httpx.Request] = []
    provider = _provider(requests, api_key="minted-token", project_id="test-project")
    with patch("google.auth.default") as default:
        await provider.aresponses("muse-ember-1.1", "Hello")
    await provider.client.close()

    assert requests[0].headers["authorization"] == "Bearer minted-token"
    default.assert_not_called()


def test_regional_endpoint_and_project_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east5")

    provider = VertexaimetaProvider()

    assert str(provider.client.base_url) == (
        "https://us-east5-aiplatform.googleapis.com/v1/projects/env-project/locations/us-east5/publishers/meta/v1/"
    )


def test_region_defaults_to_global() -> None:
    provider = VertexaimetaProvider(project_id="test-project")

    assert str(provider.client.base_url).startswith(
        "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/"
    )


def test_api_base_overrides_the_endpoint() -> None:
    provider = VertexaimetaProvider(project_id="test-project", api_base="https://gateway.example/v1")

    assert str(provider.client.base_url) == "https://gateway.example/v1/"


def test_missing_project_raises() -> None:
    with pytest.raises(MissingApiKeyError, match="GOOGLE_CLOUD_PROJECT"):
        VertexaimetaProvider()


@pytest.mark.asyncio
async def test_completion_is_refused_without_a_request() -> None:
    requests: list[httpx.Request] = []
    provider = _provider(requests, project_id="test-project")

    with pytest.raises(NotImplementedError, match="doesn't support completion"):
        await provider.acompletion("muse-ember-1.1", [{"role": "user", "content": "Hello"}])
    await provider.client.close()

    assert requests == []
