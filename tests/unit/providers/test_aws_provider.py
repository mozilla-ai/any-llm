import base64
import dataclasses
import json
import logging
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, get_args
from unittest.mock import AsyncMock, Mock, patch

import boto3
import botocore.session
import pytest
from botocore.exceptions import ClientError, ProfileNotFound
from botocore.stub import Stubber
from botocore.tokens import ScopedEnvTokenProvider
from botocore.validate import validate_parameters
from pydantic import BaseModel, ValidationError

from any_llm.exceptions import (
    ContentFilterFinishReasonError,
    InvalidRequestError,
    LengthFinishReasonError,
    MissingApiKeyError,
    UnsupportedParameterError,
)
from any_llm.providers.bedrock import BedrockProvider
from any_llm.providers.bedrock.utils import (
    _STRUCTURED_OUTPUT_TOOL_NAME,
    REASONING_EFFORT_TO_THINKING_BUDGETS,
    _convert_images_for_bedrock,
    _convert_messages,
    _convert_params,
    _convert_response,
    _convert_response_format_to_tool_spec,
    _convert_tool_spec,
    _create_openai_chunk_from_aws_chunk,
    _cut_stream_at_stop_sequence,
)
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessageFunctionToolCall,
    CompletionParams,
    ReasoningEffort,
)
from any_llm.types.messages import ParsedMessage


@contextmanager
def mock_aws_provider():  # type: ignore[no-untyped-def]
    """Mock boto3.Session so the provider builds its runtime client from a mocked session.

    Yields the mocked ``session.client`` callable (the equivalent of the old bare
    ``boto3.client`` mock), since BedrockProvider now builds a dedicated ``boto3.Session``
    per instance instead of calling the module-level ``boto3.client`` directly.
    """
    with (
        patch("any_llm.providers.bedrock.bedrock._convert_response"),
        patch("boto3.Session") as mock_session_cls,
    ):
        mock_client = Mock()
        mock_session_cls.return_value.client.return_value = mock_client
        mock_client.converse.return_value = {"output": {"message": {"content": [{"text": "response"}]}}}
        yield mock_session_cls.return_value.client


def test_boto3_client_created_with_api_base() -> None:
    """Test that the session's client is created with api_base as endpoint_url when provided."""
    custom_endpoint = "https://custom-bedrock-endpoint.amazonaws.com"

    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider(api_base=custom_endpoint, api_key="test_key")
        provider._completion(CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]))

        mock_client_call.assert_called_once()
        call_args, call_kwargs = mock_client_call.call_args
        assert call_args == ("bedrock-runtime",)
        assert call_kwargs["endpoint_url"] == custom_endpoint
        # api_key was provided, so the client is configured to sign with the bearer token.
        assert call_kwargs["config"].signature_version == "bearer"


def test_boto3_client_created_without_api_base() -> None:
    """Test that the session's client is created with None endpoint_url when api_base is not provided."""

    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider(api_key="test_key")
        provider._completion(CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]))

        mock_client_call.assert_called_once()
        call_args, call_kwargs = mock_client_call.call_args
        assert call_args == ("bedrock-runtime",)
        assert call_kwargs["endpoint_url"] is None
        assert call_kwargs["config"].signature_version == "bearer"


def test_api_key_registers_scoped_bearer_token_provider() -> None:
    """Test that api_key is forwarded as a bearer token via a per-instance token provider.

    This is what actually makes api_key/AWS_BEARER_TOKEN_BEDROCK usable per-request/per-tenant,
    instead of requiring a process-wide env var mutation.
    """
    with mock_aws_provider():
        provider = BedrockProvider(api_key="my-bearer-token")

    mock_session = provider._boto_session
    assert mock_session is not None
    mock_session._session.register_component.assert_called_once()
    component_name, token_provider = mock_session._session.register_component.call_args[0]
    assert component_name == "token_provider"
    assert token_provider.environ == {"AWS_BEARER_TOKEN_BEDROCK": "my-bearer-token"}


def test_scoped_token_provider_resolves_bearer_token_via_real_botocore_session() -> None:
    """Test the registered token provider against the real botocore session contract.

    Goes one level deeper than asserting `register_component` was called with the right
    arguments: registers the provider on a real `botocore.session.Session` (no boto3/botocore
    mocking at all) and confirms botocore's own `get_auth_token(signing_name="bedrock")` actually
    resolves our token through it, exactly as it would when a real client is constructed.
    """
    real_session = botocore.session.Session()  # type: ignore[no-untyped-call]
    real_session.register_component(  # type: ignore[no-untyped-call]
        "token_provider",
        ScopedEnvTokenProvider(  # type: ignore[no-untyped-call]
            real_session, environ={"AWS_BEARER_TOKEN_BEDROCK": "my-bearer-token"}
        ),
    )

    auth_token = real_session.get_auth_token(signing_name="bedrock")  # type: ignore[no-untyped-call]

    assert auth_token is not None
    assert auth_token.token == "my-bearer-token"  # noqa: S105


def test_no_api_key_skips_bearer_token_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that no token provider is registered and no bearer config is forced without api_key."""
    # Guard against a real AWS_BEARER_TOKEN_BEDROCK in the ambient environment, which would make
    # the provider resolve a bearer token anyway and fail this test for unrelated reasons.
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider()
        provider._completion(CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]))

    assert provider._boto_session is not None
    provider._boto_session._session.register_component.assert_not_called()
    assert "config" not in mock_client_call.call_args[1]


def test_explicit_aws_credentials_satisfy_verification_without_ambient_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that explicit AWS credential kwargs satisfy verification (regression test for #1183).

    A bare `boto3.Session()` only resolves credentials from the ambient default chain (env vars,
    `~/.aws/credentials`, instance role), so it must not be what verification relies on: it should
    fail here since there are no ambient credentials, but verification must still succeed because
    `aws_access_key_id`/`aws_secret_access_key`/`aws_session_token`/`region_name` were passed
    explicitly to the constructor. The same explicit kwargs must also be used to build the real
    session the runtime client is constructed from, not just the verification session.
    """
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    def session_factory(**kwargs: Any) -> Mock:
        session = Mock()
        session.get_credentials.return_value = Mock() if kwargs else None
        session.client.return_value = Mock()
        return session

    with (
        patch("boto3.Session", side_effect=session_factory) as mock_session_cls,
        patch("any_llm.providers.bedrock.bedrock._convert_response"),
    ):
        BedrockProvider(
            aws_access_key_id="AKIAEXAMPLE",
            aws_secret_access_key="secret",  # noqa: S106
            aws_session_token="token",  # noqa: S106
            region_name="us-west-2",
        )

    expected_session_kwargs = {
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "secret",
        "aws_session_token": "token",
        "region_name": "us-west-2",
    }
    # The verification session (first call, in _verify_and_set_api_key) and the runtime session
    # (second call, in _build_boto_session) must both be built with the explicit kwargs.
    assert mock_session_cls.call_args_list[0].kwargs == expected_session_kwargs
    assert mock_session_cls.call_args_list[1].kwargs == expected_session_kwargs


def test_profile_name_and_botocore_session_go_to_session_not_client() -> None:
    """Test that profile_name/botocore_session reach boto3.Session but never Session.client().

    boto3.Session() accepts `profile_name`/`botocore_session`, but `Session.client()` does not;
    if they leaked into the `.client()` call, real boto3 would raise a TypeError. Checked for the
    runtime client as well as the control-plane and S3 clients, which are built from the same
    kwargs.
    """
    fake_botocore_session = Mock()

    def session_factory(**kwargs: Any) -> Mock:
        session = Mock()
        session.get_credentials.return_value = Mock()
        session.client.return_value = Mock()
        return session

    with (
        patch("boto3.Session", side_effect=session_factory) as mock_session_cls,
        patch("any_llm.providers.bedrock.bedrock._convert_response"),
    ):
        provider = BedrockProvider(profile_name="my-profile", botocore_session=fake_botocore_session)
        control_client = provider._get_bedrock_control_client()
        s3_client = provider._get_s3_client()

    expected_session_kwargs = {"profile_name": "my-profile", "botocore_session": fake_botocore_session}
    for call in mock_session_cls.call_args_list:
        assert call.kwargs == expected_session_kwargs

    assert provider._boto_session is not None
    # The control-plane and S3 clients are built from the same shared `_boto_session`, so they
    # share its `.client` mock; every call recorded on it (runtime, control, S3) must be free of
    # session-only kwargs.
    assert control_client is provider._boto_session.client.return_value
    assert s3_client is provider._boto_session.client.return_value
    for call_args in provider._boto_session.client.call_args_list:
        assert "profile_name" not in call_args.kwargs
        assert "botocore_session" not in call_args.kwargs


def test_profile_name_resolution_uses_real_botocore_and_raises_profile_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test that a nonexistent `profile_name` surfaces botocore's own `ProfileNotFound`.

    Exercises real botocore profile resolution (no `boto3.Session` mocking), isolated from the
    real environment via an empty, temporary AWS config/credentials directory, so a nonexistent
    profile can't accidentally resolve to a real ambient one.
    """
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))

    with pytest.raises(ProfileNotFound):
        BedrockProvider(profile_name="nonexistent-profile")


def test_no_credentials_and_no_api_key_raises_missing_api_key_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that MissingApiKeyError is still raised with neither credentials nor an api_key."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    with patch("boto3.Session") as mock_session_cls:
        mock_session_cls.return_value.get_credentials.return_value = None

        with pytest.raises(MissingApiKeyError):
            BedrockProvider()


def test_completion_with_timeout_builds_distinct_client_with_timeout_config() -> None:
    """Test that a `timeout` kwarg is popped before reaching converse and applied via client config.

    boto3's Converse API has no `timeout` parameter, so it must never be forwarded to it.
    """
    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider(api_key="test_key")
        provider._completion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]),
            timeout=5,
        )

        # one call to build the base client, one to build the timeout-scoped client
        assert mock_client_call.call_count == 2
        timeout_call_kwargs = mock_client_call.call_args_list[1][1]
        assert timeout_call_kwargs["config"].connect_timeout == 5
        assert timeout_call_kwargs["config"].read_timeout == 5
        # bearer auth (from api_key) must still be honored on the timeout-scoped client
        assert timeout_call_kwargs["config"].signature_version == "bearer"

        converse_call_kwargs = mock_client_call.return_value.converse.call_args[1]
        assert "timeout" not in converse_call_kwargs


def test_completion_with_timeout_and_no_api_key_uses_plain_timeout_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the timeout-only branch (no bearer config to merge into) still works."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider()
        provider._completion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]),
            timeout=5,
        )

        timeout_call_kwargs = mock_client_call.call_args_list[1][1]
        assert timeout_call_kwargs["config"].connect_timeout == 5
        assert timeout_call_kwargs["config"].signature_version is None


def test_user_supplied_config_is_merged_with_bearer_signature_version() -> None:
    """A caller-supplied `config=` kwarg is preserved and merged with the forced bearer signature_version."""
    from botocore.config import Config

    user_config = Config(region_name="us-west-2")  # type: ignore[no-untyped-call]
    with mock_aws_provider() as mock_client_call:
        BedrockProvider(api_key="test_key", config=user_config)

    call_kwargs = mock_client_call.call_args[1]
    assert call_kwargs["config"].region_name == "us-west-2"
    assert call_kwargs["config"].signature_version == "bearer"


def test_completion_timeout_client_is_cached_per_timeout_value() -> None:
    """Test that repeated calls with the same timeout reuse a single cached client."""
    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider(api_key="test_key")
        params = CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}])

        provider._completion(params, timeout=5)
        provider._completion(params, timeout=5)

        # base client + one timeout-scoped client, reused across both calls
        assert mock_client_call.call_count == 2
        assert len(provider._timeout_clients) == 1


def test_timeout_client_cache_is_bounded() -> None:
    """Test that the timeout-client cache evicts old entries instead of growing without limit."""
    with mock_aws_provider():
        provider = BedrockProvider(api_key="test_key")

        for timeout in range(provider._MAX_TIMEOUT_CLIENTS + 5):
            provider._client_for_timeout(float(timeout))

        assert len(provider._timeout_clients) == provider._MAX_TIMEOUT_CLIENTS


def test_timeout_client_creation_is_thread_safe() -> None:
    """Test that concurrent calls with the same uncached timeout build exactly one client.

    `_completion` runs on executor threads via `_acompletion`; without locking the cache-miss
    path, concurrent callers could each build (and leak) their own client for the same timeout.
    """
    with mock_aws_provider() as mock_client_call:
        provider = BedrockProvider(api_key="test_key")

        with ThreadPoolExecutor(max_workers=16) as executor:
            results = list(executor.map(lambda _: provider._client_for_timeout(5.0), range(16)))

        assert len({id(client) for client in results}) == 1
        # base client (built at construction) + exactly one timeout-scoped client
        assert mock_client_call.call_count == 2


def test_completion_timeout_with_custom_client_raises_unsupported_parameter_error() -> None:
    """Test that `timeout` is rejected when a custom client is used.

    any-llm doesn't own a custom client's construction, so it can't reconfigure its connection
    timeouts. Rejecting matches the centralized `TIMEOUT_SUPPORT` contract instead of dropping a
    requested timeout, which would leave the caller believing a bound was applied.
    """
    custom_client = Mock()

    provider = BedrockProvider(client=custom_client)
    with pytest.raises(UnsupportedParameterError, match="timeout") as exc_info:
        provider._completion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]),
            timeout=5,
        )

    assert "botocore.config.Config" in str(exc_info.value)
    custom_client.converse.assert_not_called()


def test_streaming_completion_timeout_with_custom_client_raises_unsupported_parameter_error() -> None:
    """Test that the rejection happens before the streaming request is opened."""
    custom_client = Mock()

    provider = BedrockProvider(client=custom_client)
    with pytest.raises(UnsupportedParameterError, match="timeout"):
        provider._completion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}], stream=True),
            timeout=5,
        )

    custom_client.converse_stream.assert_not_called()


@pytest.mark.asyncio
async def test_acompletion_timeout_with_custom_client_raises_unsupported_parameter_error() -> None:
    """Test that the rejection surfaces through the public async entry point too."""
    custom_client = Mock()

    provider = BedrockProvider(client=custom_client)
    with pytest.raises(UnsupportedParameterError, match="timeout"):
        await provider.acompletion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            timeout=5,
        )

    custom_client.converse.assert_not_called()


def test_completion_without_timeout_still_uses_custom_client() -> None:
    """Test that a custom client keeps working when no per-request `timeout` is requested."""
    custom_client = Mock()
    custom_client.converse.return_value = {"output": {"message": {"content": [{"text": "response"}]}}}

    with patch("any_llm.providers.bedrock.bedrock._convert_response"):
        provider = BedrockProvider(client=custom_client)
        provider._completion(CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]))

    assert provider._client_for_timeout(None) is custom_client
    custom_client.converse.assert_called_once()


def test_custom_client_used_when_provided() -> None:
    """Test that a user-provided boto3 client is used instead of creating a new one."""
    custom_client = Mock()
    custom_client.converse.return_value = {"output": {"message": {"content": [{"text": "response"}]}}}

    with (
        patch("any_llm.providers.bedrock.bedrock._convert_response"),
        patch("boto3.client") as mock_boto3_client,
    ):
        provider = BedrockProvider(client=custom_client)

        provider._completion(CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}]))

        mock_boto3_client.assert_not_called()
        custom_client.converse.assert_called_once()


def test_custom_client_skips_credential_verification() -> None:
    """Test that credential verification is skipped when a custom client is provided."""
    custom_client = Mock()

    with (
        patch("boto3.Session") as mock_session,
        patch("boto3.client"),
    ):
        BedrockProvider(client=custom_client)

        mock_session.assert_not_called()


def test_custom_client_kwargs_not_forwarded_to_boto3() -> None:
    """Test that the 'client' kwarg is consumed and not forwarded to boto3.client."""
    custom_client = Mock()
    custom_client.converse.return_value = {"output": {"message": {"content": [{"text": "response"}]}}}

    with (
        patch("any_llm.providers.bedrock.bedrock._convert_response"),
        patch("boto3.client"),
    ):
        provider = BedrockProvider(client=custom_client, region_name="us-west-2")

        assert provider.client is custom_client
        assert provider.kwargs == {"region_name": "us-west-2"}


def test_completion_with_kwargs() -> None:
    """Test that additional kwargs are passed correctly to converse method."""
    model_id = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_aws_provider() as mock_boto3_client:
        provider = BedrockProvider(api_key="test_key")
        provider._completion(
            CompletionParams(
                model_id=model_id,
                messages=messages,
                max_tokens=100,
            ),
            guardrailConfig={
                "guardrailIdentifier": "Guardrail ID",
                "guardrailVersion": "Guardrail version",
                "trace": "enabled",
            },
        )

        mock_boto3_client.return_value.converse.assert_called_once_with(
            guardrailConfig={
                "guardrailIdentifier": "Guardrail ID",
                "guardrailVersion": "Guardrail version",
                "trace": "enabled",
            },
            inferenceConfig={
                "maxTokens": 100,
            },
            messages=[{"role": "user", "content": [{"text": "Hello"}]}],
            modelId=model_id,
        )


def test_completion_streaming_uses_converse_stream_on_resolved_client() -> None:
    """Test that streaming completions call converse_stream on the client resolved for the call.

    Guards against a regression where the timeout-aware client resolution (`_client_for_timeout`)
    is only wired into the non-streaming `converse` call and not `converse_stream`. Uses distinct
    base/timeout-scoped client mocks (rather than relying on `Mock().return_value` being the same
    object for every construction call) so the assertion would actually fail if `converse_stream`
    were called on the wrong client.
    """
    with mock_aws_provider() as mock_client_call:
        base_client = Mock()
        timeout_client = Mock()
        timeout_client.converse_stream.return_value = {"stream": [{"messageStart": {"role": "assistant"}}]}
        mock_client_call.side_effect = [base_client, timeout_client]

        provider = BedrockProvider(api_key="test_key")
        chunks = list(
            provider._completion(
                CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}], stream=True),
                timeout=5,
            )
        )

        timeout_client.converse_stream.assert_called_once()
        base_client.converse_stream.assert_not_called()
        assert len(chunks) == 1


@pytest.mark.parametrize("reasoning_effort", [None, *get_args(ReasoningEffort)])
def test_completion_with_custom_reasoning_effort(reasoning_effort: ReasoningEffort | None) -> None:
    """Test that reasoning_effort is correctly passed to Bedrock API."""
    model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_aws_provider() as mock_boto3_client:
        provider = BedrockProvider(api_key="test_key")
        provider._completion(
            CompletionParams(
                model_id=model_id,
                messages=messages,
                reasoning_effort=reasoning_effort,
            ),
        )

        call_kwargs = mock_boto3_client.return_value.converse.call_args[1]

        if reasoning_effort is None or reasoning_effort in ("none", "auto"):
            assert "additionalModelRequestFields" not in call_kwargs
        else:
            assert "additionalModelRequestFields" in call_kwargs
            assert call_kwargs["additionalModelRequestFields"]["reasoning_config"]["type"] == "enabled"
            assert (
                call_kwargs["additionalModelRequestFields"]["reasoning_config"]["budget_tokens"]
                == REASONING_EFFORT_TO_THINKING_BUDGETS[reasoning_effort]
            )


@contextmanager
def mock_aws_embedding_provider():  # type: ignore[no-untyped-def]
    """Mock AWS provider specifically for embedding tests."""
    with patch("boto3.Session") as mock_session_cls:
        mock_client = Mock()
        mock_session_cls.return_value.client.return_value = mock_client
        yield mock_session_cls.return_value.client, mock_client


def test_embedding_single_string() -> None:
    """Test embedding with a single string input."""
    model_id = "amazon.titan-embed-text-v1"
    input_text = "Hello world"

    mock_response_body = {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 5}

    with mock_aws_embedding_provider() as (mock_client_call, mock_client):
        mock_client.invoke_model.return_value = {"body": Mock(read=Mock(return_value=json.dumps(mock_response_body)))}

        provider = BedrockProvider(api_key="test_key")
        response = provider._embedding(model_id, input_text)

        mock_client_call.assert_called_once()
        call_args, call_kwargs = mock_client_call.call_args
        assert call_args == ("bedrock-runtime",)
        assert call_kwargs["endpoint_url"] is None
        assert call_kwargs["config"].signature_version == "bearer"

        expected_request_body = {"inputText": input_text}
        mock_client.invoke_model.assert_called_once_with(modelId=model_id, body=json.dumps(expected_request_body))

        assert response.model == model_id
        assert response.object == "list"
        assert len(response.data) == 1
        assert response.data[0].embedding == [0.1, 0.2, 0.3]
        assert response.data[0].index == 0
        assert response.usage.prompt_tokens == 5
        assert response.usage.total_tokens == 5


def test_embedding_list_of_strings() -> None:
    """Test embedding with a list of strings."""
    model_id = "amazon.titan-embed-text-v1"
    input_texts = ["Hello world", "Goodbye world"]

    mock_response_bodies = [
        {"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 5},
        {"embedding": [0.4, 0.5, 0.6], "inputTextTokenCount": 6},
    ]

    with mock_aws_embedding_provider() as (mock_client_call, mock_client):
        mock_client.invoke_model.side_effect = [
            {"body": Mock(read=Mock(return_value=json.dumps(mock_response_bodies[0])))},
            {"body": Mock(read=Mock(return_value=json.dumps(mock_response_bodies[1])))},
        ]

        provider = BedrockProvider(api_key="test_key")
        response = provider._embedding(model_id, input_texts)

        mock_client_call.assert_called_once()
        call_args, call_kwargs = mock_client_call.call_args
        assert call_args == ("bedrock-runtime",)
        assert call_kwargs["endpoint_url"] is None
        assert call_kwargs["config"].signature_version == "bearer"

        assert mock_client.invoke_model.call_count == 2
        expected_calls = [({"inputText": "Hello world"}, model_id), ({"inputText": "Goodbye world"}, model_id)]
        for i, (expected_body, expected_model) in enumerate(expected_calls):
            actual_call = mock_client.invoke_model.call_args_list[i]
            assert actual_call[1]["modelId"] == expected_model
            assert json.loads(actual_call[1]["body"]) == expected_body

        assert response.model == model_id
        assert response.object == "list"
        assert len(response.data) == 2
        assert response.data[0].embedding == [0.1, 0.2, 0.3]
        assert response.data[0].index == 0
        assert response.data[1].embedding == [0.4, 0.5, 0.6]
        assert response.data[1].index == 1
        assert response.usage.prompt_tokens == 11
        assert response.usage.total_tokens == 11


@pytest.mark.parametrize(("encoding_format", "expected"), [("float", [0.25, -0.5]), ("base64", "AACAPgAAAL8=")])
def test_embedding_applies_encoding_format(encoding_format: str, expected: list[float] | str) -> None:
    model_id = "amazon.titan-embed-text-v2:0"
    mock_response_body = {"embedding": [0.25, -0.5], "inputTextTokenCount": 1}

    with mock_aws_embedding_provider() as (_, mock_client):
        mock_client.invoke_model.return_value = {"body": Mock(read=Mock(return_value=json.dumps(mock_response_body)))}

        provider = BedrockProvider(api_key="test_key")
        response = provider._embedding(model_id, "hi", encoding_format=encoding_format)

    mock_client.invoke_model.assert_called_once_with(modelId=model_id, body=json.dumps({"inputText": "hi"}))
    assert response.data[0].embedding == expected


def test_embedding_rejects_unknown_encoding_format() -> None:
    with mock_aws_embedding_provider() as (_, mock_client):
        provider = BedrockProvider(api_key="test_key")
        with pytest.raises(UnsupportedParameterError, match="encoding_format='int8'"):
            provider._embedding("amazon.titan-embed-text-v2:0", "hi", encoding_format="int8")

    mock_client.invoke_model.assert_not_called()


def test_streaming_chunk_with_tool_use_start() -> None:
    """Test streaming chunk with tool use in contentBlockStart."""
    chunk = {
        "contentBlockStart": {
            "contentBlockIndex": 0,
            "start": {
                "toolUse": {
                    "toolUseId": "tool-123",
                    "name": "get_weather",
                }
            },
        }
    }
    tool_index_map: dict[int, int] = {}
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model", tool_index_map)

    assert result is not None
    assert len(result.choices) == 1
    assert result.choices[0].delta.tool_calls is not None
    assert len(result.choices[0].delta.tool_calls) == 1
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.id == "tool-123"
    assert tool_call.function is not None
    assert tool_call.function.name == "get_weather"
    assert tool_call.function.arguments == ""
    assert tool_index_map[0] == 0


def test_streaming_chunk_with_tool_use_delta() -> None:
    """Test streaming chunk with tool use in contentBlockDelta."""
    tool_index_map: dict[int, int] = {0: 0}
    chunk = {
        "contentBlockDelta": {
            "contentBlockIndex": 0,
            "delta": {
                "toolUse": {
                    "input": '{"location": "Paris"}',
                }
            },
        }
    }
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model", tool_index_map)

    assert result is not None
    assert result.choices[0].delta.tool_calls is not None
    assert len(result.choices[0].delta.tool_calls) == 1
    tool_call = result.choices[0].delta.tool_calls[0]
    assert tool_call.function is not None
    assert tool_call.function.arguments == '{"location": "Paris"}'


def test_streaming_chunk_with_multiple_tool_calls() -> None:
    """Test streaming with multiple tool calls tracks indices correctly."""
    tool_index_map: dict[int, int] = {}

    chunk1 = {
        "contentBlockStart": {
            "contentBlockIndex": 0,
            "start": {"toolUse": {"toolUseId": "tool-1", "name": "func_a"}},
        }
    }
    result1 = _create_openai_chunk_from_aws_chunk(chunk1, "test-model", tool_index_map)
    assert result1 is not None
    assert result1.choices[0].delta.tool_calls is not None
    assert result1.choices[0].delta.tool_calls[0].index == 0

    chunk2 = {
        "contentBlockStart": {
            "contentBlockIndex": 1,
            "start": {"toolUse": {"toolUseId": "tool-2", "name": "func_b"}},
        }
    }
    result2 = _create_openai_chunk_from_aws_chunk(chunk2, "test-model", tool_index_map)
    assert result2 is not None
    assert result2.choices[0].delta.tool_calls is not None
    assert result2.choices[0].delta.tool_calls[0].index == 1

    assert tool_index_map == {0: 0, 1: 1}


def test_streaming_chunk_with_reasoning_content_start() -> None:
    """Test streaming chunk with reasoning content in contentBlockStart."""
    chunk = {
        "contentBlockStart": {
            "contentBlockIndex": 0,
            "start": {"reasoningContent": {}},
        }
    }
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == ""


def test_streaming_chunk_with_reasoning_content_delta() -> None:
    """Test streaming chunk with reasoning content in contentBlockDelta."""
    chunk = {
        "contentBlockDelta": {
            "contentBlockIndex": 0,
            "delta": {"reasoningContent": {"text": "Let me think..."}},
        }
    }
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "Let me think..."


def test_streaming_chunk_with_text_content() -> None:
    """Test streaming chunk with text content."""
    chunk = {
        "contentBlockDelta": {
            "contentBlockIndex": 0,
            "delta": {"text": "Hello world"},
        }
    }
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].delta.content == "Hello world"


def test_streaming_chunk_message_stop_tool_use() -> None:
    """Test streaming chunk with messageStop for tool_use."""
    chunk = {"messageStop": {"stopReason": "tool_use"}}
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].finish_reason == "tool_calls"


def test_streaming_chunk_message_stop_max_tokens() -> None:
    """Test streaming chunk with messageStop for max_tokens."""
    chunk = {"messageStop": {"stopReason": "max_tokens"}}
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].finish_reason == "length"


def test_streaming_chunk_message_stop_end_turn() -> None:
    """Test streaming chunk with messageStop for end_turn."""
    chunk = {"messageStop": {"stopReason": "end_turn"}}
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].finish_reason == "stop"


def test_streaming_chunk_message_start() -> None:
    """Test streaming chunk with messageStart."""
    chunk = {"messageStart": {"role": "assistant"}}
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].delta.content == ""


def test_streaming_chunk_unknown_type_returns_none() -> None:
    """Test streaming chunk with unknown type returns None."""
    chunk: dict[str, Any] = {"unknownField": {}}
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is None


def test_streaming_chunk_content_block_start_text() -> None:
    """Test streaming chunk with contentBlockStart for text (no special block)."""
    chunk = {
        "contentBlockStart": {
            "contentBlockIndex": 0,
            "start": {},
        }
    }
    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.choices[0].delta.content == ""


def test_convert_images_for_bedrock_with_base64_image() -> None:
    """Test converting base64 image from OpenAI format to Bedrock format."""
    test_image_data = b"test image bytes"
    base64_data = base64.b64encode(test_image_data).decode("utf-8")

    content: list[dict[str, Any]] = [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_data}"}},
    ]

    result = _convert_images_for_bedrock(content)

    assert len(result) == 2
    assert result[0] == {"text": "What is in this image?"}
    assert result[1]["image"]["format"] == "png"
    assert result[1]["image"]["source"]["bytes"] == test_image_data


def test_convert_images_for_bedrock_with_jpeg_image() -> None:
    """Test converting JPEG image from OpenAI format to Bedrock format."""
    test_image_data = b"jpeg image bytes"
    base64_data = base64.b64encode(test_image_data).decode("utf-8")

    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_data}"}},
    ]

    result = _convert_images_for_bedrock(content)

    assert len(result) == 1
    assert result[0]["image"]["format"] == "jpeg"
    assert result[0]["image"]["source"]["bytes"] == test_image_data


def test_convert_images_for_bedrock_with_multiple_images() -> None:
    """Test converting multiple images in a single message."""
    image1_data = b"image one"
    image2_data = b"image two"
    base64_data1 = base64.b64encode(image1_data).decode("utf-8")
    base64_data2 = base64.b64encode(image2_data).decode("utf-8")

    content: list[dict[str, Any]] = [
        {"type": "text", "text": "Compare these images."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_data1}"}},
        {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{base64_data2}"}},
    ]

    result = _convert_images_for_bedrock(content)

    assert len(result) == 3
    assert result[0] == {"text": "Compare these images."}
    assert result[1]["image"]["format"] == "png"
    assert result[1]["image"]["source"]["bytes"] == image1_data
    assert result[2]["image"]["format"] == "webp"
    assert result[2]["image"]["source"]["bytes"] == image2_data


def test_convert_images_for_bedrock_raises_for_url_images() -> None:
    """Test that URL-based images raise InvalidRequestError."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
    ]

    with pytest.raises(InvalidRequestError, match="URL-based images are not supported"):
        _convert_images_for_bedrock(content)


def test_convert_images_for_bedrock_text_only() -> None:
    """Test converting content with only text blocks."""
    content = [
        {"type": "text", "text": "Hello world"},
    ]

    result = _convert_images_for_bedrock(content)

    assert len(result) == 1
    assert result[0] == {"text": "Hello world"}


def test_convert_images_for_bedrock_raises_for_malformed_data_uri_missing_semicolon() -> None:
    """Test that malformed data URI without semicolon raises InvalidRequestError."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": "data:image/pngbase64,abc123"}},
    ]

    with pytest.raises(InvalidRequestError, match="missing semicolon separator"):
        _convert_images_for_bedrock(content)


def test_convert_images_for_bedrock_raises_for_missing_base64_marker() -> None:
    """Test that data URI without base64 marker raises InvalidRequestError."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": "data:image/png;abc123"}},
    ]

    with pytest.raises(InvalidRequestError, match="missing 'base64,' marker"):
        _convert_images_for_bedrock(content)


def test_convert_images_for_bedrock_raises_for_unsupported_format() -> None:
    """Test that unsupported image formats raise InvalidRequestError."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": "data:image/bmp;base64,abc123"}},
    ]

    with pytest.raises(InvalidRequestError, match="Unsupported image format: 'bmp'"):
        _convert_images_for_bedrock(content)


def test_convert_images_for_bedrock_raises_for_invalid_base64() -> None:
    """Test that invalid base64 data raises InvalidRequestError."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,not-valid-base64!!!"}},
    ]

    with pytest.raises(InvalidRequestError, match="Invalid base64 image data"):
        _convert_images_for_bedrock(content)


def test_convert_images_for_bedrock_normalizes_jpg_to_jpeg() -> None:
    """Test that jpg format is normalized to jpeg for Bedrock compatibility."""
    test_image_data = b"jpg image bytes"
    base64_data = base64.b64encode(test_image_data).decode("utf-8")

    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{base64_data}"}},
    ]

    result = _convert_images_for_bedrock(content)

    assert len(result) == 1
    assert result[0]["image"]["format"] == "jpeg"
    assert result[0]["image"]["source"]["bytes"] == test_image_data


def test_convert_messages_with_image_content() -> None:
    """Test that _convert_messages correctly handles messages with image content."""
    test_image_data = b"test image"
    base64_data = base64.b64encode(test_image_data).decode("utf-8")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_data}"}},
            ],
        }
    ]

    system_message, formatted_messages = _convert_messages(messages)

    assert system_message == []
    assert len(formatted_messages) == 1
    assert formatted_messages[0]["role"] == "user"
    assert len(formatted_messages[0]["content"]) == 2
    assert formatted_messages[0]["content"][0] == {"text": "What is in this image?"}
    assert formatted_messages[0]["content"][1]["image"]["format"] == "png"
    assert formatted_messages[0]["content"][1]["image"]["source"]["bytes"] == test_image_data


def test_convert_messages_with_string_content() -> None:
    """Test that _convert_messages still works with simple string content."""
    messages = [{"role": "user", "content": "Hello world"}]

    system_message, formatted_messages = _convert_messages(messages)

    assert system_message == []
    assert len(formatted_messages) == 1
    assert formatted_messages[0] == {"role": "user", "content": [{"text": "Hello world"}]}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ([], None),
        (["First instruction."], [{"text": "First instruction."}]),
        (
            ["First instruction.", "Second instruction."],
            [{"text": "First instruction."}, {"text": "Second instruction."}],
        ),
        ([[{"type": "text", "text": "日本語で答えてください。"}]], [{"text": "日本語で答えてください。"}]),
        (
            ["First", [{"type": "text", "text": "Second"}, {"type": "text", "text": "Third"}]],
            [{"text": "First"}, {"text": "Second"}, {"text": "Third"}],
        ),
        ([[{"type": "text", "text": "  Keep whitespace.\n"}]], [{"text": "  Keep whitespace.\n"}]),
    ],
)
def test_convert_params_preserves_system_content(
    contents: list[Any], expected: list[dict[str, Any]] | None, stream: bool
) -> None:
    messages = [{"role": "system", "content": content} for content in contents]
    messages.append({"role": "user", "content": "Hello"})
    original_messages = deepcopy(messages)
    params = CompletionParams(model_id="anthropic.claude-sonnet-4", messages=messages, stream=stream)

    result = _convert_params(params, {})

    assert result.get("system") == expected
    assert result["messages"] == [{"role": "user", "content": [{"text": "Hello"}]}]
    assert messages == original_messages
    assert params.messages == original_messages
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    operation_model = service_model.operation_model("ConverseStream" if stream else "Converse")
    validate_parameters(result, operation_model.input_shape)  # type: ignore[no-untyped-call]


@pytest.mark.parametrize(
    "content",
    [None, 123, "", [], ["text"], [{"type": "text", "text": ""}], [{"type": "text", "text": 123}]],
)
def test_convert_params_rejects_invalid_system_content(content: Any) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "system", "content": content}, {"role": "user", "content": "Hello"}],
    )

    with pytest.raises(InvalidRequestError, match="System message content"):
        _convert_params(params, {})


def test_convert_params_rejects_non_text_system_blocks() -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[
            {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]},
            {"role": "user", "content": "Hello"},
        ],
    )

    with pytest.raises(UnsupportedParameterError, match="system content"):
        _convert_params(params, {})


@pytest.mark.parametrize(
    ("model_id", "expected_system"),
    [
        ("anthropic.claude-sonnet-4", [{"text": "Keep this"}, {"cachePoint": {"type": "default"}}]),
        ("deepseek.v3-v1:0", [{"text": "Keep this"}]),
    ],
)
def test_convert_params_drops_system_text_annotations(model_id: str, expected_system: list[dict[str, Any]]) -> None:
    params = CompletionParams(
        model_id=model_id,
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": "Keep this", "cache_control": {"type": "ephemeral"}}],
            },
            {"role": "user", "content": "Hello"},
        ],
    )

    result = _convert_params(params, {})

    assert result["system"] == expected_system


def _assert_valid_converse_request(result: dict[str, Any]) -> None:
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    validate_parameters(result, service_model.operation_model("Converse").input_shape)  # type: ignore[no-untyped-call]


def _marked_tool_turn(model_id: str) -> CompletionParams:
    ephemeral = {"type": "ephemeral"}
    return CompletionParams(
        model_id=model_id,
        messages=[
            {"role": "system", "content": "Be brief.", "extra_content": {"cache_control": ephemeral}},
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "w", "arguments": "{}"}}],
                "extra_content": {"cache_control": ephemeral},
            },
            {"role": "tool", "tool_call_id": "t1", "content": "Sunny", "cache_control": ephemeral},
            {"role": "user", "content": [{"type": "text", "text": "Thanks", "cache_control": ephemeral}]},
        ],
    )


@pytest.mark.parametrize("model_id", ["us.anthropic.claude-sonnet-4-5", "us.amazon.nova-pro-v1:0"])
def test_convert_params_places_a_cache_point_after_each_marked_message(model_id: str) -> None:
    result = _convert_params(_marked_tool_turn(model_id), {})

    cache_point = {"cachePoint": {"type": "default"}}
    assert result["system"] == [{"text": "Be brief."}, cache_point]
    assert result["messages"] == [
        {"role": "user", "content": [{"text": "Weather?"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "w", "input": {}}}, cache_point]},
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "t1", "content": [{"text": "Sunny"}]}},
                cache_point,
                {"text": "Thanks"},
                cache_point,
            ],
        },
    ]
    _assert_valid_converse_request(result)


def test_convert_params_places_ergo_cache_points_only_after_user_text() -> None:
    result = _convert_params(_marked_tool_turn("global.amazon.ergo-1.0"), {})

    cache_point = {"cachePoint": {"type": "default"}}
    assert result["system"] == [{"text": "Be brief."}, cache_point]
    assert result["messages"] == [
        {"role": "user", "content": [{"text": "Weather?"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "w", "input": {}}}]},
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "t1", "content": [{"text": "Sunny"}]}},
                {"text": "Thanks"},
                cache_point,
            ],
        },
    ]
    _assert_valid_converse_request(result)


def test_convert_params_drops_an_ergo_cache_point_that_opens_a_user_message() -> None:
    params = CompletionParams(
        model_id="global.amazon.ergo-1.0",
        messages=[
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
                "cache_control": {"type": "ephemeral"},
            },
        ],
    )

    result = _convert_params(params, {})

    assert all("cachePoint" not in block for block in result["messages"][0]["content"])


@pytest.mark.parametrize("model_id", ["deepseek.v3-v1:0", "us.meta.llama3-3-70b-instruct-v1:0", "arn:aws:bedrock:x"])
def test_convert_params_sends_no_cache_point_to_a_model_that_does_not_cache(model_id: str) -> None:
    params = CompletionParams(
        model_id=model_id,
        messages=[{"role": "user", "content": "Hi", "extra_content": {"cache_control": {"type": "ephemeral"}}}],
    )

    result = _convert_params(params, {})

    assert result["messages"] == [{"role": "user", "content": [{"text": "Hi"}]}]


@pytest.mark.parametrize(
    ("marks", "expected"),
    [
        ([{"type": "ephemeral"}], {"type": "default"}),
        ([{"type": "ephemeral", "ttl": "5m"}], {"type": "default", "ttl": "5m"}),
        ([{"type": "ephemeral", "ttl": "5m"}, {"type": "ephemeral", "ttl": "1h"}], {"type": "default", "ttl": "1h"}),
    ],
)
def test_convert_params_cache_point_keeps_the_longest_ttl(
    marks: list[dict[str, Any]], expected: dict[str, Any]
) -> None:
    params = CompletionParams(
        model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hi", "cache_control": mark} for mark in marks],
                "extra_content": {"cache_control": marks[0]},
            }
        ],
    )

    result = _convert_params(params, {})

    assert result["messages"][0]["content"][-1] == {"cachePoint": expected}
    _assert_valid_converse_request(result)


@pytest.mark.parametrize("model_id", ["us.amazon.nova-pro-v1:0", "global.amazon.ergo-1.0"])
def test_convert_params_cache_point_leaves_out_a_ttl_the_model_may_not_support(model_id: str) -> None:
    params = CompletionParams(
        model_id=model_id,
        messages=[
            {"role": "user", "content": "Hi", "extra_content": {"cache_control": {"type": "ephemeral", "ttl": "1h"}}}
        ],
    )

    result = _convert_params(params, {})

    assert result["messages"][0]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_convert_params_shortens_a_1h_cache_point_a_hoisted_shorter_one_precedes() -> None:
    params = CompletionParams(
        model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[
            {"role": "user", "content": "Hi", "extra_content": {"cache_control": {"type": "ephemeral", "ttl": "1h"}}},
            {"role": "system", "content": "S", "extra_content": {"cache_control": {"type": "ephemeral", "ttl": "5m"}}},
        ],
    )

    result = _convert_params(params, {})

    assert result["system"] == [{"text": "S"}, {"cachePoint": {"type": "default", "ttl": "5m"}}]
    assert result["messages"] == [{"role": "user", "content": [{"text": "Hi"}, {"cachePoint": {"type": "default"}}]}]
    _assert_valid_converse_request(result)


def test_convert_params_keeps_a_1h_cache_point_before_a_shorter_one() -> None:
    params = CompletionParams(
        model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[
            {"role": "system", "content": "S", "extra_content": {"cache_control": {"type": "ephemeral", "ttl": "1h"}}},
            {"role": "user", "content": "Hi", "extra_content": {"cache_control": {"type": "ephemeral"}}},
        ],
    )

    result = _convert_params(params, {})

    assert result["system"] == [{"text": "S"}, {"cachePoint": {"type": "default", "ttl": "1h"}}]
    assert result["messages"] == [{"role": "user", "content": [{"text": "Hi"}, {"cachePoint": {"type": "default"}}]}]


def test_convert_params_ignores_a_cache_control_that_is_not_ephemeral() -> None:
    params = CompletionParams(
        model_id="global.amazon.ergo-1.0",
        messages=[{"role": "user", "content": "Hi", "extra_content": {"cache_control": {"type": "persistent"}}}],
    )

    result = _convert_params(params, {})

    assert result["messages"] == [{"role": "user", "content": [{"text": "Hi"}]}]


def test_convert_params_keeps_the_last_four_cache_points() -> None:
    ephemeral = {"cache_control": {"type": "ephemeral"}}
    params = CompletionParams(
        model_id="us.amazon.nova-pro-v1:0",
        messages=[
            {"role": "system", "content": "S", "extra_content": ephemeral},
            *(
                {"role": role, "content": text, "extra_content": ephemeral}
                for text, role in [("a", "user"), ("b", "assistant"), ("c", "user"), ("d", "assistant")]
            ),
        ],
    )

    result = _convert_params(params, {})

    cache_point = {"cachePoint": {"type": "default"}}
    assert result["system"] == [{"text": "S"}]
    assert [message["content"] for message in result["messages"]] == [[{"text": text}, cache_point] for text in "abcd"]
    _assert_valid_converse_request(result)


def test_convert_params_hoists_late_system_messages() -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[
            {"role": "system", "content": "First"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "system", "content": "Second"},
            {"role": "user", "content": "Again"},
        ],
    )

    result = _convert_params(params, {})

    assert result["system"] == [{"text": "First"}, {"text": "Second"}]
    assert result["messages"] == [
        {"role": "user", "content": [{"text": "Hello"}]},
        {"role": "assistant", "content": [{"text": "Hi"}]},
        {"role": "user", "content": [{"text": "Again"}]},
    ]


@pytest.mark.parametrize("content", [None, "Message instruction", [{"type": "text", "text": "Message instruction"}]])
def test_convert_params_preserves_native_system_precedence(content: Any) -> None:
    messages = [{"role": "system", "content": content}] if content is not None else []
    messages.append({"role": "user", "content": "Hello"})
    params = CompletionParams(model_id="anthropic.claude-sonnet-4", messages=messages)
    kwargs = {"system": [{"text": "Native instruction"}]}
    original_kwargs = deepcopy(kwargs)

    result = _convert_params(params, kwargs)

    expected = "Native instruction" if content is None else "Message instruction"
    assert result["system"] == [{"text": expected}]
    assert kwargs == original_kwargs


def test_completion_with_images() -> None:
    """Test that completion correctly processes image content."""
    test_image_data = b"test image bytes"
    base64_data = base64.b64encode(test_image_data).decode("utf-8")

    model_id = "us.anthropic.claude-3-5-haiku-20241022-v1:0"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_data}"}},
            ],
        }
    ]

    with mock_aws_provider() as mock_boto3_client:
        provider = BedrockProvider(api_key="test_key")
        provider._completion(CompletionParams(model_id=model_id, messages=messages))

        call_args = mock_boto3_client.return_value.converse.call_args[1]
        assert call_args["modelId"] == model_id
        assert len(call_args["messages"]) == 1
        assert call_args["messages"][0]["role"] == "user"
        assert len(call_args["messages"][0]["content"]) == 2
        assert call_args["messages"][0]["content"][0] == {"text": "Describe this image."}
        assert call_args["messages"][0]["content"][1]["image"]["format"] == "png"
        assert call_args["messages"][0]["content"][1]["image"]["source"]["bytes"] == test_image_data


@pytest.mark.parametrize(
    "content",
    [
        [{"text": "Hello!"}],
        [{"toolUse": {"toolUseId": "t1", "name": "get_weather", "input": {}}}],
    ],
    ids=["text", "tool_call"],
)
def test_convert_response_takes_its_id_from_the_aws_request_id(content: list[dict[str, Any]]) -> None:
    """A Converse body carries no id or creation time, which used to come back as "" and 0."""
    response: dict[str, Any] = {
        "output": {"message": {"content": content}},
        "stopReason": "tool_use" if "toolUse" in content[0] else "end_turn",
        "ResponseMetadata": {"RequestId": "req-1"},
    }

    result = _convert_response(response)

    assert result.id == "req-1"
    assert result.created > 0


def test_convert_response_without_a_request_id_mints_one() -> None:
    response: dict[str, Any] = {"output": {"message": {"content": [{"text": "Hello!"}]}}, "stopReason": "end_turn"}

    first, second = _convert_response(response), _convert_response(response)

    assert first.id.startswith("chatcmpl-")
    assert first.id != second.id


def test_convert_response_extracts_cached_tokens() -> None:
    """Test that cacheReadInputTokens is extracted into prompt_tokens_details."""
    response: dict[str, Any] = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
            "cacheReadInputTokens": 80,
            "cacheWriteInputTokens": 20,
        },
    }

    result = _convert_response(response)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 200  # 100 + 80 + 20
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 250  # 200 + 50
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 80


def test_convert_response_without_cached_tokens() -> None:
    """Test that prompt_tokens_details is None when no cached tokens are present."""
    response: dict[str, Any] = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
        },
    }

    result = _convert_response(response)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 150
    assert result.usage.prompt_tokens_details is None


def test_convert_response_tool_calls_extracts_cached_tokens() -> None:
    """Test that cached tokens are extracted for tool call responses."""
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tool-123",
                            "name": "get_weather",
                            "input": {"location": "Paris"},
                        }
                    }
                ]
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
            "cacheReadInputTokens": 80,
        },
    }

    result = _convert_response(response)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 180  # 100 + 80
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 80


def test_convert_response_keeps_assistant_text_alongside_a_tool_call() -> None:
    """A turn that speaks and then calls a tool keeps the sentence, the way Converse sent it.

    Converse returns the model's own text as a separate text block in the same message as the
    toolUse block, and the streaming converter forwards those deltas. The non-streaming path
    used to hand back content=None, so the caller could not replay what the model already said
    and the model would announce its plan a second time on the next turn.
    """
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {"text": "I will look up the weather in Paris."},
                    {
                        "toolUse": {
                            "toolUseId": "tool-123",
                            "name": "get_weather",
                            "input": {"location": "Paris"},
                        }
                    },
                ]
            }
        },
        "stopReason": "tool_use",
    }

    result = _convert_response(response)

    message = result.choices[0].message
    assert message.content == "I will look up the weather in Paris."
    assert message.tool_calls is not None
    assert len(message.tool_calls) == 1
    tool_call = message.tool_calls[0]
    assert isinstance(tool_call, ChatCompletionMessageFunctionToolCall)
    assert tool_call.function.name == "get_weather"
    assert result.choices[0].finish_reason == "tool_calls"


def test_convert_response_joins_every_text_block_before_a_tool_call() -> None:
    """Converse can split the model's text across several blocks; all of them are the answer."""
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {"text": "Let me check. "},
                    {"text": "Paris first."},
                    {
                        "toolUse": {
                            "toolUseId": "tool-456",
                            "name": "get_weather",
                            "input": {"location": "Paris"},
                        }
                    },
                ]
            }
        },
        "stopReason": "tool_use",
    }

    result = _convert_response(response)

    assert result.choices[0].message.content == "Let me check. Paris first."


def test_convert_response_tool_call_without_text_reports_no_content() -> None:
    """A bare tool call still reports content None rather than an empty string.

    This is the guard on the fix above: joining an empty list yields "", and a caller that
    distinguishes "the model said nothing" from "the model said the empty string" would see a
    behaviour change on every tool call that carried no text.
    """
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tool-789",
                            "name": "get_weather",
                            "input": {"location": "Paris"},
                        }
                    }
                ]
            }
        },
        "stopReason": "tool_use",
    }

    result = _convert_response(response)

    assert result.choices[0].message.content is None
    assert result.choices[0].message.tool_calls is not None


def test_streaming_metadata_chunk_extracts_cached_tokens() -> None:
    """Test that the metadata streaming event extracts cached tokens into usage."""
    chunk: dict[str, Any] = {
        "metadata": {
            "usage": {
                "inputTokens": 100,
                "outputTokens": 50,
                "totalTokens": 150,
                "cacheReadInputTokens": 80,
                "cacheWriteInputTokens": 20,
            }
        }
    }

    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.usage is not None
    assert result.usage.prompt_tokens == 200  # 100 + 80 + 20
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 250
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 80


def test_streaming_metadata_chunk_without_cached_tokens() -> None:
    """Test that streaming metadata works without cached tokens."""
    chunk: dict[str, Any] = {
        "metadata": {
            "usage": {
                "inputTokens": 100,
                "outputTokens": 50,
                "totalTokens": 150,
            }
        }
    }

    result = _create_openai_chunk_from_aws_chunk(chunk, "test-model")

    assert result is not None
    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.completion_tokens == 50
    assert result.usage.prompt_tokens_details is None


def test_convert_tool_spec_none_parameters() -> None:
    """Regression: parameters=None must not pass None to Bedrock's inputSchema."""
    tool_config = _convert_tool_spec(
        [{"type": "function", "function": {"name": "ping", "parameters": None}}],
        tool_choice=None,
    )
    spec = tool_config["tools"][0]["toolSpec"]
    assert spec["name"] == "ping"
    assert spec["inputSchema"]["json"] is not None
    assert spec["inputSchema"]["json"]["properties"] == {}


def test_convert_tool_spec_with_parameters() -> None:
    """Parameters present must be forwarded as-is to inputSchema."""
    params = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    tool_config = _convert_tool_spec(
        [{"type": "function", "function": {"name": "search", "parameters": params}}],
        tool_choice=None,
    )
    assert tool_config["tools"][0]["toolSpec"]["inputSchema"]["json"] == params


def test_convert_tool_spec_empty_description() -> None:
    """Regression: an empty description ("") must be coerced to a non-empty string.

    Bedrock's Converse API requires toolSpec.description to have a minimum length of 1.
    LangChain serializes tools without a docstring as ``"description": ""``; ``.get(default)``
    only fires when the key is missing, so the empty string must be coerced explicitly.
    """
    # (a) description present but empty -> coerced to " "
    tool_config = _convert_tool_spec(
        [{"type": "function", "function": {"name": "ping", "description": "", "parameters": None}}],
        tool_choice=None,
    )
    assert tool_config["tools"][0]["toolSpec"]["description"] == " "

    # (b) description key missing -> existing behaviour preserved
    tool_config = _convert_tool_spec(
        [{"type": "function", "function": {"name": "ping", "parameters": None}}],
        tool_choice=None,
    )
    assert tool_config["tools"][0]["toolSpec"]["description"] == " "


@pytest.fixture
def tool_choice_tools() -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": "lookup"}},
        {"type": "function", "function": {"name": "search"}},
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (None, None),
        ("auto", None),
        ("required", {"any": {}}),
        ({"type": "function", "function": {"name": "search"}}, {"tool": {"name": "search"}}),
    ],
)
def test_convert_params_preserves_tool_choice(
    tool_choice_tools: list[dict[str, Any]],
    tool_choice: str | dict[str, Any] | None,
    expected: dict[str, Any] | None,
    stream: bool,
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        tool_choice=tool_choice,
        stream=stream,
    )
    original = deepcopy(params)

    result = _convert_params(params, {})

    assert result["toolConfig"].get("toolChoice") == expected
    assert [tool["toolSpec"]["name"] for tool in result["toolConfig"]["tools"]] == ["lookup", "search"]
    assert params == original
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    operation_model = service_model.operation_model("ConverseStream" if stream else "Converse")
    validate_parameters(result, operation_model.input_shape)  # type: ignore[no-untyped-call]


@pytest.mark.parametrize("with_history", [False, True])
def test_convert_params_none_tool_choice_withholds_tools(
    tool_choice_tools: list[dict[str, Any]], with_history: bool
) -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Look up the answer"}]
    if with_history:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "The answer"},
            ]
        )
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4", messages=messages, tools=tool_choice_tools, tool_choice="none"
    )

    result = _convert_params(params, {})

    if with_history:
        assert [tool["toolSpec"]["name"] for tool in result["toolConfig"]["tools"]] == ["lookup"]
        assert "toolChoice" not in result["toolConfig"]
    else:
        assert "toolConfig" not in result


@pytest.mark.parametrize(
    "tool_choice",
    [
        {},
        {"type": "function"},
        {"type": "custom", "function": {"name": "lookup"}},
        {"type": "function", "function": None},
        {"type": "function", "function": {}},
        {"type": "function", "function": {"name": ""}},
        {"type": "function", "function": {"name": 123}},
        {"type": "function", "function": {"name": "missing"}},
        {"type": "function", "function": {"name": "lookup", "unexpected": True}},
        {"type": "function", "function": {"name": "lookup"}, "unexpected": True},
    ],
)
def test_convert_params_rejects_invalid_tool_choice(
    tool_choice_tools: list[dict[str, Any]], tool_choice: dict[str, Any]
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        tool_choice=tool_choice,
    )

    with pytest.raises(InvalidRequestError, match="tool_choice"):
        _convert_params(params, {})


@pytest.mark.parametrize("tool_choice", ["", "unsupported"])
def test_convert_params_rejects_unsupported_tool_choice(
    tool_choice_tools: list[dict[str, Any]], tool_choice: str
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        tool_choice=tool_choice,
    )

    with pytest.raises(UnsupportedParameterError, match="tool_choice"):
        _convert_params(params, {})


@pytest.mark.parametrize("tool_choice", ["required", {"type": "function", "function": {"name": "lookup"}}])
def test_convert_params_rejects_forced_tool_choice_without_tools(tool_choice: str | dict[str, Any]) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tool_choice=tool_choice,
    )

    with pytest.raises(InvalidRequestError, match="tool_choice"):
        _convert_params(params, {})


@pytest.mark.parametrize("tool_choice", [None, "auto"])
def test_convert_params_omits_unused_tool_config(tool_choice: str | None) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tool_choice=tool_choice,
    )

    assert "toolConfig" not in _convert_params(params, {})


@pytest.mark.parametrize("tool_choice", ["required", {"type": "function", "function": {"name": "lookup"}}])
@pytest.mark.parametrize("reasoning_effort", ["low", "high"])
def test_convert_params_rejects_forced_tool_choice_with_manual_thinking(
    tool_choice_tools: list[dict[str, Any]], tool_choice: str | dict[str, Any], reasoning_effort: Any
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
    )

    with pytest.raises(UnsupportedParameterError, match="tool_choice with reasoning_effort"):
        _convert_params(params, {})


@pytest.mark.parametrize("tool_choice", [None, "auto"])
def test_convert_params_allows_automatic_tool_choice_with_manual_thinking(
    tool_choice_tools: list[dict[str, Any]], tool_choice: str | None
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        tool_choice=tool_choice,
        reasoning_effort="high",
    )

    result = _convert_params(params, {})

    assert "toolChoice" not in result["toolConfig"]
    assert result["additionalModelRequestFields"]["reasoning_config"]["type"] == "enabled"


class _City(BaseModel):
    name: str


class _Forecast(BaseModel):
    city: _City
    days: list[_City]


class _Inventory(BaseModel):
    counts: dict[str, int]


class _KeywordNames(BaseModel):
    additionalProperties: str  # noqa: N815 - the point of the test is a field named like a keyword
    properties: str


@dataclasses.dataclass
class _CityDataclass:
    name: str


ANTHROPIC_MODEL_IDS = [
    "anthropic.claude-3-haiku-20240307-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
]


@pytest.mark.parametrize("model_id", ANTHROPIC_MODEL_IDS)
def test_convert_params_response_format_pydantic_forces_structured_output_tool(model_id: str) -> None:
    """response_format with a Pydantic model forces a single synthetic tool call for Claude models."""
    result = _convert_params(
        CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], response_format=_City),
        {},
    )

    tool_config = result["toolConfig"]
    assert len(tool_config["tools"]) == 1
    tool_spec = tool_config["tools"][0]["toolSpec"]
    assert tool_spec["name"] == _STRUCTURED_OUTPUT_TOOL_NAME
    assert tool_spec["inputSchema"]["json"] == _City.model_json_schema()
    assert tool_config["toolChoice"] == {"tool": {"name": _STRUCTURED_OUTPUT_TOOL_NAME}}


def test_convert_params_response_format_dataclass_forces_structured_output_tool() -> None:
    """response_format also supports plain dataclasses, not just Pydantic models."""
    result = _convert_params(
        CompletionParams(
            model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_CityDataclass,
        ),
        {},
    )

    tool_spec = result["toolConfig"]["tools"][0]["toolSpec"]
    assert tool_spec["name"] == _STRUCTURED_OUTPUT_TOOL_NAME
    assert tool_spec["inputSchema"]["json"]["properties"]["name"]["type"] == "string"


def test_convert_params_response_format_json_schema_dict_forces_structured_output_tool() -> None:
    """response_format as an OpenAI-style json_schema dict is also supported."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    result = _convert_params(
        CompletionParams(
            model_id="anthropic.claude-3-haiku-20240307-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_schema", "json_schema": {"schema": schema}},
        ),
        {},
    )

    assert result["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"] == schema


def test_convert_params_response_format_json_schema_missing_schema_key_raises() -> None:
    """A json_schema envelope without 'schema' must raise a controlled ValueError, not KeyError."""
    with pytest.raises(ValueError, match=r"json_schema\.schema"):
        _convert_params(
            CompletionParams(
                model_id="anthropic.claude-3-haiku-20240307-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format={"type": "json_schema", "json_schema": {}},
            ),
            {},
        )


def test_convert_params_response_format_json_schema_missing_envelope_raises() -> None:
    """A json_schema type without a 'json_schema' key must also raise a controlled ValueError."""
    with pytest.raises(ValueError, match=r"json_schema\.schema"):
        _convert_params(
            CompletionParams(
                model_id="anthropic.claude-3-haiku-20240307-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format={"type": "json_schema"},
            ),
            {},
        )


def test_convert_params_response_format_json_schema_non_dict_schema_raises() -> None:
    """A json_schema envelope whose 'schema' is not a dict must raise instead of building an invalid toolSpec."""
    with pytest.raises(ValueError, match=r"json_schema\.schema"):
        _convert_params(
            CompletionParams(
                model_id="anthropic.claude-3-haiku-20240307-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format={"type": "json_schema", "json_schema": {"schema": None}},
            ),
            {},
        )


@pytest.mark.parametrize("model_id", ["xai.grok-4-fast", "deepseek.v3-v1:0", "us.amazon.nova-lite-v1:0"])
def test_convert_params_reasoning_effort_on_non_claude_model_raises(model_id: str) -> None:
    """Non-Claude models reject Claude's `reasoning_config` object, so it is never sent to them."""
    with pytest.raises(UnsupportedParameterError, match="reasoning_effort"):
        _convert_params(
            CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], reasoning_effort="low"),
            {},
        )


@pytest.mark.parametrize(
    "model_id",
    [
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
        "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/a1b2c3d4e5f6",
        "arn:aws:bedrock:us-east-1:123456789012:imported-model/a1b2c3d4e5f6",
    ],
)
def test_convert_params_reasoning_effort_on_opaque_arn_keeps_claude_shape(model_id: str) -> None:
    """An ARN that does not name its model may front Claude, so it is not refused."""
    result = _convert_params(
        CompletionParams(
            model_id=model_id,
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="low",
        ),
        {},
    )

    assert result["additionalModelRequestFields"]["reasoning_config"] == {
        "type": "enabled",
        "budget_tokens": REASONING_EFFORT_TO_THINKING_BUDGETS["low"],
    }


@pytest.mark.parametrize("reasoning_effort", [None, "none", "auto"])
def test_convert_params_without_reasoning_on_non_claude_model_sends_no_reasoning_config(
    reasoning_effort: ReasoningEffort | None,
) -> None:
    result = _convert_params(
        CompletionParams(
            model_id="xai.grok-4-fast",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=reasoning_effort,
        ),
        {},
    )

    assert "additionalModelRequestFields" not in result


@pytest.mark.parametrize(
    "tool_choice",
    [None, "auto", "required", {"type": "function", "function": {"name": _STRUCTURED_OUTPUT_TOOL_NAME}}],
)
@pytest.mark.parametrize("reasoning_effort", [None, "auto", "none"])
def test_convert_params_preserves_structured_output_tool_choice(
    tool_choice_tools: list[dict[str, Any]], tool_choice: str | dict[str, Any] | None, reasoning_effort: Any
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        response_format=_City,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
    )

    result = _convert_params(params, {})

    assert result["toolConfig"]["toolChoice"] == {"tool": {"name": _STRUCTURED_OUTPUT_TOOL_NAME}}
    assert [tool["toolSpec"]["name"] for tool in result["toolConfig"]["tools"]] == [
        "lookup",
        "search",
        _STRUCTURED_OUTPUT_TOOL_NAME,
    ]


@pytest.mark.parametrize("tool_choice", ["none", {"type": "function", "function": {"name": "lookup"}}])
def test_convert_params_rejects_conflicting_structured_output_tool_choice(
    tool_choice_tools: list[dict[str, Any]], tool_choice: str | dict[str, Any]
) -> None:
    params = CompletionParams(
        model_id="anthropic.claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tool_choice_tools,
        response_format=_City,
        tool_choice=tool_choice,
    )

    with pytest.raises(UnsupportedParameterError, match="tool_choice"):
        _convert_params(params, {})


def test_convert_params_response_format_with_reasoning_effort_raises() -> None:
    """Claude rejects forced tool use while extended thinking is enabled, so the combination is refused."""
    with pytest.raises(UnsupportedParameterError, match="reasoning_effort"):
        _convert_params(
            CompletionParams(
                model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format=_City,
                reasoning_effort="high",
            ),
            {},
        )


@pytest.mark.parametrize("reasoning_effort", ["none", "auto", None])
def test_convert_params_response_format_allows_disabled_reasoning(reasoning_effort: Any) -> None:
    """reasoning_effort values that do not enable extended thinking still allow response_format."""
    result = _convert_params(
        CompletionParams(
            model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_City,
            reasoning_effort=reasoning_effort,
        ),
        {},
    )

    assert result["toolConfig"]["toolChoice"] == {"tool": {"name": _STRUCTURED_OUTPUT_TOOL_NAME}}
    assert "additionalModelRequestFields" not in result


def test_convert_params_response_format_json_object_raises() -> None:
    """json_object has no schema to build a tool from, so it must raise like the direct Anthropic provider."""
    with pytest.raises(UnsupportedParameterError):
        _convert_params(
            CompletionParams(
                model_id="anthropic.claude-3-haiku-20240307-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format={"type": "json_object"},
            ),
            {},
        )


def test_convert_params_response_format_empty_dict_raises() -> None:
    """An empty dict must not be treated as "no response_format" (it's falsy but not None)."""
    with pytest.raises(ValueError, match="Unsupported response_format type"):
        _convert_params(
            CompletionParams(
                model_id="anthropic.claude-3-haiku-20240307-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format={},
            ),
            {},
        )


def test_convert_response_format_to_tool_spec_unsupported_dict_type_raises() -> None:
    """A response_format dict whose type is neither json_schema nor json_object is rejected."""
    with pytest.raises(ValueError, match="Unsupported response_format type"):
        _convert_response_format_to_tool_spec({"type": "text"}, "bedrock")


def test_convert_response_format_to_tool_spec_non_dict_non_type_raises() -> None:
    """A response_format that is neither a structured-output type nor a dict is rejected."""
    with pytest.raises(ValueError, match="Unsupported response_format"):
        _convert_response_format_to_tool_spec("invalid", "bedrock")  # type: ignore[arg-type]


GPT_OSS_MODEL_IDS = ["openai.gpt-oss-20b-1:0", "us.openai.gpt-oss-120b-1:0", "openai.gpt-oss-safeguard-120b"]


def _validate_converse(result: dict[str, Any], *, stream: bool = False) -> None:
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    operation_model = service_model.operation_model("ConverseStream" if stream else "Converse")
    validate_parameters(result, operation_model.input_shape)  # type: ignore[no-untyped-call]


@pytest.mark.parametrize("model_id", GPT_OSS_MODEL_IDS)
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_convert_params_gpt_oss_sends_reasoning_effort_as_its_own_field(model_id: str, effort: str) -> None:
    result = _convert_params(
        CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], reasoning_effort=effort),  # type: ignore[arg-type]
        {},
    )

    assert result["additionalModelRequestFields"] == {"reasoning_effort": effort}
    _validate_converse(result)


@pytest.mark.parametrize("effort", ["minimal", "xhigh"])
def test_convert_params_gpt_oss_refuses_an_effort_it_has_no_level_for(effort: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=f"reasoning_effort '{effort}'"):
        _convert_params(
            CompletionParams(
                model_id="openai.gpt-oss-20b-1:0",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort=effort,  # type: ignore[arg-type]
            ),
            {},
        )


def test_convert_params_gpt_oss_keeps_a_forced_tool_with_reasoning_effort() -> None:
    """The forced-tool refusal is Claude's extended thinking; gpt-oss has no such rule."""
    result = _convert_params(
        CompletionParams(
            model_id="openai.gpt-oss-20b-1:0",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            tool_choice="required",
            reasoning_effort="low",
        ),
        {},
    )

    assert result["toolConfig"]["toolChoice"] == {"any": {}}
    assert result["additionalModelRequestFields"] == {"reasoning_effort": "low"}


@pytest.mark.parametrize("model_id", GPT_OSS_MODEL_IDS)
@pytest.mark.parametrize(
    "response_format", [_City, {"type": "json_schema", "json_schema": {"name": "city", "schema": {"type": "object"}}}]
)
def test_convert_params_gpt_oss_refuses_response_format(model_id: str, response_format: Any) -> None:
    """Bedrock does not hold gpt-oss to a schema, so a request for one is refused rather than answered in prose."""
    with pytest.raises(UnsupportedParameterError, match="response_format"):
        _convert_params(
            CompletionParams(
                model_id=model_id, messages=[{"role": "user", "content": "hi"}], response_format=response_format
            ),
            {},
        )


_ERGO = "global.amazon.ergo-1.0"
_QWEN_CODER = "qwen.qwen3-coder-30b-a3b-v1:0"
_OTHER_QWEN = "qwen.qwen3-coder-480b-a35b-v1:0"
ERGO_MODEL_IDS = ["amazon.ergo-1.0", "us.amazon.ergo-1.0", "global.amazon.ergo-1.0"]


@pytest.mark.parametrize("model_id", ERGO_MODEL_IDS)
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_convert_params_ergo_sends_reasoning_effort_as_its_own_field(model_id: str, effort: str) -> None:
    result = _convert_params(
        CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], reasoning_effort=effort),  # type: ignore[arg-type]
        {},
    )

    assert result["additionalModelRequestFields"] == {"reasoning": {"effort": effort, "summary": "auto"}}
    _validate_converse(result)


@pytest.mark.parametrize("effort", ["none", "auto"])
def test_convert_params_ergo_sends_nothing_for_an_effort_that_disables_reasoning(effort: str) -> None:
    """Ergo rejects "none", so an effort that switches reasoning off is left out instead of sent."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,  # type: ignore[arg-type]
        ),
        {},
    )

    assert "additionalModelRequestFields" not in result
    _validate_converse(result)


def test_convert_params_ergo_keeps_an_additional_field_the_caller_sent() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="medium",
        ),
        {"additionalModelRequestFields": {"top_k": 5}},
    )

    assert result["additionalModelRequestFields"] == {
        "top_k": 5,
        "reasoning": {"effort": "medium", "summary": "auto"},
    }


def test_convert_params_ergo_asks_for_a_reasoning_summary_beside_an_effort() -> None:
    """Ergo returns its reasoning encrypted unless a summary is asked for, so an effort asks for one."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="medium",
        ),
        {},
    )

    assert result["additionalModelRequestFields"]["reasoning"] == {"effort": "medium", "summary": "auto"}
    _validate_converse(result)


def test_convert_params_ergo_keeps_the_summary_a_caller_asked_for() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="low",
        ),
        {"additionalModelRequestFields": {"reasoning": {"summary": "detailed"}}},
    )

    assert result["additionalModelRequestFields"]["reasoning"] == {"effort": "low", "summary": "detailed"}


def test_convert_params_ergo_merges_the_reasoning_a_caller_sent() -> None:
    """A caller's own reasoning keys survive, and the parameter wins on effort, the documented knob."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="low",
        ),
        {"additionalModelRequestFields": {"reasoning": {"effort": "high", "verbosity": "terse"}}},
    )

    assert result["additionalModelRequestFields"]["reasoning"] == {
        "effort": "low",
        "verbosity": "terse",
        "summary": "auto",
    }


def test_convert_params_ergo_keeps_a_forced_tool_with_reasoning_effort() -> None:
    """The forced-tool refusal is Claude's extended thinking; Ergo takes both, checked live."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            tool_choice="required",
            reasoning_effort="low",
        ),
        {},
    )

    assert result["toolConfig"]["toolChoice"] == {"any": {}}
    assert result["additionalModelRequestFields"] == {"reasoning": {"effort": "low", "summary": "auto"}}


def test_convert_params_ergo_refuses_an_effort_it_has_no_level_for() -> None:
    with pytest.raises(UnsupportedParameterError, match="reasoning_effort 'minimal'"):
        _convert_params(
            CompletionParams(
                model_id="global.amazon.ergo-1.0",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="minimal",
            ),
            {},
        )


NOVA_2_LITE_MODEL_IDS = ["amazon.nova-2-lite-v1:0", "us.amazon.nova-2-lite-v1:0", "global.amazon.nova-2-lite-v1:0"]


@pytest.mark.parametrize("model_id", NOVA_2_LITE_MODEL_IDS)
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_convert_params_nova_2_lite_sends_reasoning_effort_as_its_reasoning_config(model_id: str, effort: str) -> None:
    result = _convert_params(
        CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], reasoning_effort=effort),  # type: ignore[arg-type]
        {},
    )

    assert result["additionalModelRequestFields"] == {
        "reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}
    }
    _validate_converse(result)


@pytest.mark.parametrize("effort", ["none", "auto"])
def test_convert_params_nova_2_lite_sends_nothing_for_an_effort_that_disables_reasoning(effort: str) -> None:
    """Nova 2 Lite reasons only when asked, so leaving the field out keeps reasoning off."""
    result = _convert_params(
        CompletionParams(
            model_id="us.amazon.nova-2-lite-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,  # type: ignore[arg-type]
        ),
        {},
    )

    assert "additionalModelRequestFields" not in result


@pytest.mark.parametrize("effort", ["minimal", "xhigh", "max"])
def test_convert_params_nova_2_lite_refuses_an_effort_it_has_no_level_for(effort: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=f"reasoning_effort '{effort}'"):
        _convert_params(
            CompletionParams(
                model_id="us.amazon.nova-2-lite-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort=effort,  # type: ignore[arg-type]
            ),
            {},
        )


def test_convert_params_nova_2_lite_keeps_an_additional_field_the_caller_sent() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="us.amazon.nova-2-lite-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="medium",
        ),
        {"additionalModelRequestFields": {"inferenceConfig": {"topK": 5}}},
    )

    assert result["additionalModelRequestFields"] == {
        "inferenceConfig": {"topK": 5},
        "reasoningConfig": {"type": "enabled", "maxReasoningEffort": "medium"},
    }


@pytest.mark.parametrize("effort", ["low", "medium"])
def test_convert_params_nova_2_lite_keeps_sampling_and_the_token_limit_below_high_effort(effort: str) -> None:
    result = _convert_params(
        CompletionParams(
            model_id="us.amazon.nova-2-lite-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,  # type: ignore[arg-type]
            max_tokens=3000,
            temperature=0.5,
            top_p=0.9,
        ),
        {},
    )

    assert result["inferenceConfig"] == {"maxTokens": 3000, "temperature": 0.5, "topP": 0.9}


def test_convert_params_nova_2_lite_leaves_out_what_high_effort_refuses(caplog: pytest.LogCaptureFixture) -> None:
    """At high effort Nova 2 Lite refuses maxTokens, temperature and topP, so they are not sent."""
    with caplog.at_level(logging.WARNING, logger="any_llm"):
        result = _convert_params(
            CompletionParams(
                model_id="us.amazon.nova-2-lite-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="high",
                max_tokens=3000,
                temperature=0.5,
                top_p=0.9,
                stop=["END"],
            ),
            {},
        )

    assert result["inferenceConfig"] == {"stopSequences": ["END"]}
    assert "maxTokens, temperature, topP" in caplog.text
    _validate_converse(result)


def test_convert_params_nova_2_lite_warns_about_nothing_at_high_effort_when_nothing_was_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="any_llm"):
        result = _convert_params(
            CompletionParams(
                model_id="us.amazon.nova-2-lite-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="high",
            ),
            {},
        )

    assert "inferenceConfig" not in result
    assert "Nova 2 Lite" not in caplog.text


def test_convert_params_nova_2_lite_keeps_a_forced_tool_with_reasoning_effort() -> None:
    """The forced-tool refusal is Claude's extended thinking; Nova 2 Lite takes both, checked live."""
    result = _convert_params(
        CompletionParams(
            model_id="us.amazon.nova-2-lite-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            tool_choice="required",
            reasoning_effort="low",
        ),
        {},
    )

    assert result["toolConfig"]["toolChoice"] == {"any": {}}
    assert result["additionalModelRequestFields"] == {
        "reasoningConfig": {"type": "enabled", "maxReasoningEffort": "low"}
    }


GROK_REASONING_MODEL_IDS = ["us.xai.grok-4.6", "global.xai.grok-4.6", "us.xai.grok-4.7", "global.xai.grok-4.7"]


@pytest.mark.parametrize("model_id", GROK_REASONING_MODEL_IDS)
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_convert_params_grok_sends_reasoning_effort_as_its_reasoning_object(model_id: str, effort: str) -> None:
    """Converse ignores a flat `reasoning_effort` for Grok, so the level goes in `reasoning.effort`."""
    result = _convert_params(
        CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], reasoning_effort=effort),  # type: ignore[arg-type]
        {},
    )

    assert result["additionalModelRequestFields"] == {"reasoning": {"effort": effort}}
    _validate_converse(result)


@pytest.mark.parametrize("effort", ["none", "auto"])
def test_convert_params_grok_sends_nothing_for_an_effort_that_disables_reasoning(effort: str) -> None:
    """Grok always reasons, so these leave the level to the model's default."""
    result = _convert_params(
        CompletionParams(
            model_id="us.xai.grok-4.6",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,  # type: ignore[arg-type]
        ),
        {},
    )

    assert "additionalModelRequestFields" not in result


@pytest.mark.parametrize("effort", ["minimal", "max"])
def test_convert_params_grok_refuses_an_effort_it_has_no_level_for(effort: str) -> None:
    with pytest.raises(UnsupportedParameterError, match=f"reasoning_effort '{effort}'"):
        _convert_params(
            CompletionParams(
                model_id="us.xai.grok-4.7",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort=effort,  # type: ignore[arg-type]
            ),
            {},
        )


def test_convert_params_grok_keeps_the_callers_additional_fields_and_reasoning_keys() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="us.xai.grok-4.6",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="high",
        ),
        {"additionalModelRequestFields": {"search": True, "reasoning": {"effort": "low", "extra": 1}}},
    )

    assert result["additionalModelRequestFields"] == {"search": True, "reasoning": {"effort": "high", "extra": 1}}


def test_convert_params_grok_replaces_a_reasoning_field_that_is_not_an_object() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="us.xai.grok-4.6",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="medium",
        ),
        {"additionalModelRequestFields": {"reasoning": "on"}},
    )

    assert result["additionalModelRequestFields"] == {"reasoning": {"effort": "medium"}}


def test_convert_params_grok_keeps_a_forced_tool_with_reasoning_effort() -> None:
    """The forced-tool refusal is Claude's extended thinking; Grok takes every toolChoice beside reasoning."""
    result = _convert_params(
        CompletionParams(
            model_id="us.xai.grok-4.7",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            tool_choice="required",
            reasoning_effort="low",
        ),
        {},
    )

    assert result["toolConfig"]["toolChoice"] == {"any": {}}
    assert result["additionalModelRequestFields"] == {"reasoning": {"effort": "low"}}


@pytest.mark.parametrize(
    "response_format",
    [
        _City,
        {
            "type": "json_schema",
            "json_schema": {
                "name": "city",
                "description": "A city",
                "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
            },
        },
    ],
)
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
def test_convert_params_sends_native_response_format_as_output_config(model_id: str, response_format: Any) -> None:
    result = _convert_params(
        CompletionParams(
            model_id=model_id,
            messages=[{"role": "user", "content": "hi"}],
            response_format=response_format,
        ),
        {},
    )

    text_format = result["outputConfig"]["textFormat"]
    assert text_format["type"] == "json_schema"
    json_schema = text_format["structure"]["jsonSchema"]
    sent = json.loads(json_schema["schema"])
    assert sent["type"] == "object"
    assert sent["additionalProperties"] is False
    assert "toolConfig" not in result
    _validate_converse(result)


def test_convert_params_ergo_names_the_schema_a_json_schema_dict_names() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "city",
                    "description": "A city",
                    "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                },
            },
        ),
        {},
    )

    json_schema = result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]
    assert json_schema["name"] == "city"
    assert json_schema["description"] == "A city"


def test_convert_params_ergo_keeps_the_callers_tools_beside_a_response_format() -> None:
    """The format is native, so no reserved structured-output tool is forced and the caller's tools stay."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            response_format=_City,
        ),
        {},
    )

    assert [tool["toolSpec"]["name"] for tool in result["toolConfig"]["tools"]] == ["get_weather"]
    assert "outputConfig" in result
    _validate_converse(result)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["none", {"type": "function", "function": {"name": "search"}}])
def test_qwen_schema_preserves_tool_choice(
    tool_choice_tools: list[dict[str, Any]], stream: bool, choice: str | dict[str, Any]
) -> None:
    params = CompletionParams(
        model_id=_QWEN_CODER,
        messages=[{"role": "user", "content": "hi"}],
        tools=tool_choice_tools,
        tool_choice=choice,
        response_format=_CityDataclass,
        stream=stream,
    )
    result = _convert_params(params, {})

    if choice == "none":
        assert "toolConfig" not in result
    else:
        assert result["toolConfig"]["toolChoice"] == {"tool": {"name": "search"}}
        assert [tool["toolSpec"]["name"] for tool in result["toolConfig"]["tools"]] == ["lookup", "search"]
    assert result["outputConfig"]["textFormat"]["type"] == "json_schema"
    _validate_converse(result, stream=stream)


def test_convert_params_ergo_streams_with_a_response_format() -> None:
    """Ergo emits the JSON as text, so unlike Claude's forced-tool emulation a stream is allowed."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_City,
            stream=True,
        ),
        {},
    )

    assert "outputConfig" in result
    _validate_converse(result, stream=True)


@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
def test_convert_params_native_output_refuses_a_json_object_format(model_id: str) -> None:
    """Converse has no "any JSON" mode, so a caller asking for one is told to name a schema."""
    with pytest.raises(UnsupportedParameterError, match="json_object"):
        _convert_params(
            CompletionParams(
                model_id=model_id,
                messages=[{"role": "user", "content": "hi"}],
                response_format={"type": "json_object"},
            ),
            {},
        )


def test_convert_params_ergo_closes_every_object_in_a_pydantic_schema() -> None:
    """Pydantic closes no object, and Converse refuses a schema in which any object stays open."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_Forecast,
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["additionalProperties"] is False
    assert sent["$defs"]["_City"]["additionalProperties"] is False
    _validate_converse(result)


def test_convert_params_ergo_closes_an_object_that_names_no_properties() -> None:
    """A bare ``{"type": "object"}`` is still an object schema, and still has to be closed."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "blob", "schema": {"type": "object"}},
            },
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent == {"type": "object", "additionalProperties": False}


def test_convert_params_ergo_closes_an_object_typed_by_a_list() -> None:
    """A hand-written schema can spell the type as a list, as OpenAI's own examples do."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "blob",
                    "schema": {"type": ["object", "null"], "properties": {"name": {"type": "string"}}},
                },
            },
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["additionalProperties"] is False


def test_convert_params_ergo_leaves_the_callers_schema_alone() -> None:
    """The closing happens on a copy, so the caller's dict is unchanged and reusable."""
    caller_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
    }
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": caller_schema},
            },
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["additionalProperties"] is False
    assert caller_schema == {"type": "object", "properties": {"name": {"type": "string"}}}


def test_convert_params_ergo_keeps_a_schema_that_is_already_closed() -> None:
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "city",
                    "schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
            },
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["additionalProperties"] is False
    assert sent["required"] == ["name"]
    _validate_converse(result)


def test_convert_params_ergo_refuses_a_map_shaped_schema() -> None:
    """Bedrock accepts no ``additionalProperties`` but ``false``, so a map has no native form."""
    with pytest.raises(UnsupportedParameterError, match="additionalProperties"):
        _convert_params(
            CompletionParams(
                model_id="global.amazon.ergo-1.0",
                messages=[{"role": "user", "content": "hi"}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "inventory",
                        "schema": {
                            "type": "object",
                            "properties": {"counts": {"type": "object", "additionalProperties": {"type": "integer"}}},
                        },
                    },
                },
            ),
            {},
        )


def test_convert_params_ergo_refuses_a_pydantic_dict_field() -> None:
    """A ``dict`` field reaches the same refusal, so a model that maps keys is not silently narrowed."""
    with pytest.raises(UnsupportedParameterError, match="additionalProperties"):
        _convert_params(
            CompletionParams(
                model_id="global.amazon.ergo-1.0",
                messages=[{"role": "user", "content": "hi"}],
                response_format=_Inventory,
            ),
            {},
        )


def test_convert_params_ergo_reads_no_field_name_as_a_keyword() -> None:
    """A field can be named ``properties`` or ``additionalProperties``; the walk must not treat it as one."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_KeywordNames,
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["additionalProperties"] is False
    assert sent["properties"] == {
        "additionalProperties": {"title": "Additionalproperties", "type": "string"},
        "properties": {"title": "Properties", "type": "string"},
    }
    _validate_converse(result)


def test_convert_params_ergo_keeps_the_maps_that_hold_schemas_intact() -> None:
    """``$defs`` and ``properties`` hold subschemas; the walk closes what they hold, not them."""
    result = _convert_params(
        CompletionParams(
            model_id="global.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hi"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "nested",
                    "schema": {
                        "type": "object",
                        "$defs": {"properties": {"type": "object", "properties": {"x": {"type": "string"}}}},
                        "properties": {"p": {"$ref": "#/$defs/properties"}, "d": {"type": "string", "default": "a"}},
                    },
                },
            },
        ),
        {},
    )

    sent = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["additionalProperties"] is False
    assert sent["$defs"]["properties"]["additionalProperties"] is False
    assert set(sent["properties"]) == {"p", "d"}
    assert sent["properties"]["d"] == {"type": "string", "default": "a"}


def test_convert_params_claude_tool_spec_leaves_the_schema_open() -> None:
    """The forced-tool emulation sends the schema unchanged: Converse only closes native formats."""
    result = _convert_params(
        CompletionParams(
            model_id="anthropic.claude-3-haiku-20240307-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_City,
        ),
        {},
    )

    schema = result["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert "additionalProperties" not in schema


def test_convert_params_response_format_non_anthropic_model_raises() -> None:
    """Non-Claude Bedrock model families keep raising, unaffected by the Claude-specific fix."""
    with pytest.raises(UnsupportedParameterError) as excinfo:
        _convert_params(
            CompletionParams(
                model_id="amazon.nova-lite-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format=_City,
            ),
            {},
        )
    assert "nova" in str(excinfo.value).lower()


@pytest.mark.parametrize(
    "model_id",
    [
        *ANTHROPIC_MODEL_IDS,
        *GPT_OSS_MODEL_IDS,
        *ERGO_MODEL_IDS,
        _QWEN_CODER,
        _OTHER_QWEN,
        "qwen.qwen3-coder-30b-a3b-v1:1",
        "amazon.nova-lite-v1:0",
        "mistral.devstral-2-123b",
    ],
)
def test_supports_completion_response_format_agrees_with_convert_params(model_id: str) -> None:
    """The per-model answer is the one `_convert_params` acts on, so a caller can trust it before sending."""
    params = CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "hi"}], response_format=_City)
    try:
        _convert_params(params, {})
    except UnsupportedParameterError:
        accepted = False
    else:
        accepted = True

    assert BedrockProvider.supports_completion_response_format(model_id) is accepted


def test_convert_params_response_format_combines_with_existing_tools() -> None:
    """User-supplied tools are preserved alongside the synthetic structured-output tool."""
    result = _convert_params(
        CompletionParams(
            model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            response_format=_City,
            tools=[{"type": "function", "function": {"name": "get_weather", "parameters": None}}],
        ),
        {},
    )

    tool_names = {t["toolSpec"]["name"] for t in result["toolConfig"]["tools"]}
    assert tool_names == {"get_weather", _STRUCTURED_OUTPUT_TOOL_NAME}
    assert result["toolConfig"]["toolChoice"] == {"tool": {"name": _STRUCTURED_OUTPUT_TOOL_NAME}}


def test_convert_params_response_format_with_streaming_raises() -> None:
    """response_format + stream=True is rejected rather than silently emitting tool-call deltas."""
    with pytest.raises(UnsupportedParameterError):
        _convert_params(
            CompletionParams(
                model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format=_City,
                stream=True,
            ),
            {},
        )


def test_convert_params_rejects_reserved_tool_name_with_response_format() -> None:
    """A user tool named like the synthetic structured-output tool must not collide with it."""
    with pytest.raises(InvalidRequestError, match=_STRUCTURED_OUTPUT_TOOL_NAME):
        _convert_params(
            CompletionParams(
                model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                response_format=_City,
                tools=[{"type": "function", "function": {"name": _STRUCTURED_OUTPUT_TOOL_NAME, "parameters": None}}],
            ),
            {},
        )


def test_convert_params_rejects_reserved_tool_name_without_response_format() -> None:
    """The reserved name is rejected even without response_format, since a genuine call to it
    would otherwise be silently misinterpreted as structured output by `_convert_response`.
    """
    with pytest.raises(InvalidRequestError, match=_STRUCTURED_OUTPUT_TOOL_NAME):
        _convert_params(
            CompletionParams(
                model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": _STRUCTURED_OUTPUT_TOOL_NAME, "parameters": None}}],
            ),
            {},
        )


def _replayed_search(*, repeat: bool = False) -> list[dict[str, Any]]:
    """A conversation that called `web_search`, as an agent loop replays it."""
    turns: list[dict[str, Any]] = [{"role": "user", "content": "find it"}]
    for index in range(2 if repeat else 1):
        call_id = f"call_{index}"
        turns.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
                ],
            }
        )
        turns.append({"role": "tool", "tool_call_id": call_id, "content": "results"})
    turns.append({"role": "user", "content": "Answer now."})
    return turns


def test_convert_params_declares_replayed_tools_when_none_are_passed() -> None:
    """Converse refuses toolUse/toolResult blocks in a request with no toolConfig."""
    result = _convert_params(
        CompletionParams(model_id="nvidia.nemotron-super-3-120b", messages=_replayed_search(repeat=True)),
        {},
    )

    assert result["toolConfig"] == {
        "tools": [
            {
                "toolSpec": {
                    "name": "web_search",
                    "description": " ",
                    "inputSchema": {"json": {"type": "object", "properties": {}}},
                }
            }
        ]
    }


def test_convert_params_keeps_the_passed_tools_over_replayed_ones() -> None:
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": None}}]
    result = _convert_params(
        CompletionParams(model_id="nvidia.nemotron-super-3-120b", messages=_replayed_search(), tools=tools),
        {},
    )

    assert [tool["toolSpec"]["name"] for tool in result["toolConfig"]["tools"]] == ["get_weather"]


def test_convert_params_sends_no_tool_config_without_tools_or_tool_calls() -> None:
    result = _convert_params(
        CompletionParams(model_id="nvidia.nemotron-super-3-120b", messages=[{"role": "user", "content": "hi"}]),
        {},
    )

    assert "toolConfig" not in result


@pytest.mark.parametrize(
    ("stop", "expected"),
    [
        ("END", ["END"]),
        (["END", "STOP"], ["END", "STOP"]),
        (None, None),
        ("", None),
        ([], None),
    ],
)
def test_convert_params_normalizes_stop_sequences(stop: str | list[str] | None, expected: list[str] | None) -> None:
    """Converse types stopSequences as a list, so a scalar `stop` must be wrapped before botocore sees it."""
    result = _convert_params(
        CompletionParams(
            model_id="anthropic.claude-sonnet-4", messages=[{"role": "user", "content": "Hello"}], stop=stop, top_p=0.5
        ),
        {},
    )

    assert result["inferenceConfig"].get("stopSequences") == expected
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    validate_parameters(result, service_model.operation_model("Converse").input_shape)  # type: ignore[no-untyped-call]


def test_convert_params_forwards_zero_temperature() -> None:
    """temperature=0.0 asks for greedy decoding and must not be dropped as a falsy value."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], temperature=0.0),
        {},
    )

    assert result["inferenceConfig"] == {"temperature": 0.0}


def test_convert_params_forwards_zero_top_p() -> None:
    """top_p=0.0 is inside the documented range, so it must reach inferenceConfig."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}], top_p=0.0),
        {},
    )

    assert result["inferenceConfig"] == {"topP": 0.0}


def test_convert_params_omits_unset_sampling_params() -> None:
    """Params the caller never set stay absent so the model applies its own defaults."""
    result = _convert_params(
        CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "hi"}]),
        {},
    )

    assert "inferenceConfig" not in result


def test_convert_response_structured_output_tool_call_becomes_content() -> None:
    """The synthetic structured-output tool call is unwrapped back into message.content."""
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tool-123",
                            "name": _STRUCTURED_OUTPUT_TOOL_NAME,
                            "input": {"name": "Paris"},
                        }
                    }
                ]
            }
        },
        "stopReason": "tool_use",
    }

    result = _convert_response(response)

    message = result.choices[0].message
    assert result.choices[0].finish_reason == "stop"
    assert message.content == json.dumps({"name": "Paris"})
    assert message.tool_calls is None


def test_convert_response_structured_output_preserves_usage_and_reasoning() -> None:
    """Usage and reasoning content must survive the structured-output unwrap, not just the JSON content."""
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "The capital of France is Paris."}}},
                    {
                        "toolUse": {
                            "toolUseId": "tool-123",
                            "name": _STRUCTURED_OUTPUT_TOOL_NAME,
                            "input": {"name": "Paris"},
                        }
                    },
                ]
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
            "cacheReadInputTokens": 80,
        },
    }

    result = _convert_response(response)

    message = result.choices[0].message
    assert result.choices[0].finish_reason == "stop"
    assert message.content == json.dumps({"name": "Paris"})
    assert message.tool_calls is None
    assert message.reasoning is not None
    assert message.reasoning.content == "The capital of France is Paris."
    assert result.usage is not None
    assert result.usage.prompt_tokens == 180  # 100 + 80
    assert result.usage.completion_tokens == 50
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 80


def test_convert_response_real_tool_call_not_treated_as_structured_output() -> None:
    """A genuine (non-sentinel) tool call must still take the normal tool_calls path."""
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tool-123",
                            "name": "get_weather",
                            "input": {"location": "Paris"},
                        }
                    }
                ]
            }
        },
        "stopReason": "tool_use",
    }

    result = _convert_response(response)

    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].message.content is None
    assert result.choices[0].message.tool_calls is not None
    tool_call = result.choices[0].message.tool_calls[0]
    assert isinstance(tool_call, ChatCompletionMessageFunctionToolCall)
    assert tool_call.function.name == "get_weather"


def test_convert_response_multiple_tool_calls_not_treated_as_structured_output() -> None:
    """Even if the sentinel name appears, more than one tool call must not be unwrapped as content."""
    response: dict[str, Any] = {
        "output": {
            "message": {
                "content": [
                    {"toolUse": {"toolUseId": "t1", "name": _STRUCTURED_OUTPUT_TOOL_NAME, "input": {"name": "Paris"}}},
                    {"toolUse": {"toolUseId": "t2", "name": "get_weather", "input": {"location": "Paris"}}},
                ]
            }
        },
        "stopReason": "tool_use",
    }

    result = _convert_response(response)

    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].message.tool_calls is not None
    assert len(result.choices[0].message.tool_calls) == 2


def test_convert_messages_merges_consecutive_user_messages() -> None:
    """Bedrock rejects two user turns in a row, so a user message after a tool-result flush
    extends that turn instead of starting another."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "screenshot"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "here"},
        {"role": "user", "content": [{"type": "text", "text": "what is in it"}]},
    ]
    _, formatted_messages = _convert_messages(messages)

    assert [message["role"] for message in formatted_messages] == ["user", "assistant", "user"]
    assert formatted_messages[-1]["content"] == [
        {"toolResult": {"toolUseId": "t1", "content": [{"text": "here"}]}},
        {"text": "what is in it"},
    ]


def test_convert_messages_sends_tool_result_text_parts_as_text_blocks() -> None:
    """OpenAI lets a tool message carry a list of text parts instead of a string."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "content": [{"type": "text", "text": "18 degrees"}, {"type": "text", "text": "sunny"}],
        },
    ]
    _, formatted_messages = _convert_messages(messages)

    assert formatted_messages[-1] == {
        "role": "user",
        "content": [
            {"toolResult": {"toolUseId": "t1", "content": [{"text": "18 degrees"}, {"text": "sunny"}]}},
        ],
    }


@pytest.mark.parametrize(
    "tool_calls", [None, [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]]
)
def test_convert_params_sends_assistant_text_parts_as_text_blocks(tool_calls: list[dict[str, Any]] | None) -> None:
    """OpenAI lets an assistant message carry a list of text parts instead of a string."""
    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me check."},
            {"type": "text", "text": ""},
            {"type": "refusal", "refusal": "I can't share that part."},
        ],
    }
    if tool_calls:
        assistant["tool_calls"] = tool_calls
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}, assistant, {"role": "user", "content": "ok"}]
    if tool_calls:
        messages.insert(2, {"role": "tool", "tool_call_id": "t1", "content": "done"})

    result = _convert_params(CompletionParams(model_id="anthropic.claude-sonnet-4", messages=messages), {})

    expected: list[dict[str, Any]] = [{"text": "Let me check."}, {"text": "I can't share that part."}]
    if tool_calls:
        expected.append({"toolUse": {"toolUseId": "t1", "name": "f", "input": {}}})
    assert result["messages"][1] == {"role": "assistant", "content": expected}
    _validate_converse(result)


def test_convert_params_sends_cache_point_after_assistant_text_parts() -> None:
    """docs/caching.md puts a breakpoint on a content part, which an assistant turn can carry too."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello!", "cache_control": {"type": "ephemeral"}}]},
        {"role": "user", "content": "and now?"},
    ]
    result = _convert_params(CompletionParams(model_id="anthropic.claude-sonnet-4", messages=messages), {})

    assert result["messages"][1]["content"] == [{"text": "Hello!"}, {"cachePoint": {"type": "default"}}]
    _validate_converse(result)


def test_convert_messages_refuses_assistant_part_that_is_not_text() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
    ]
    with pytest.raises(UnsupportedParameterError, match="assistant content"):
        _convert_messages(messages)


@pytest.mark.parametrize(
    ("content", "refusal", "expected"),
    [
        (None, "I can't share that.", [{"text": "I can't share that."}]),
        ("Here you go.", "I can't share the rest.", [{"text": "Here you go."}, {"text": "I can't share the rest."}]),
        (None, "", []),
        (None, None, []),
    ],
)
def test_convert_params_sends_an_assistant_refusal_as_text(
    content: str | None, refusal: str | None, expected: list[dict[str, Any]]
) -> None:
    """Chat Completions carries a refusal in its own field, beside the refusal parts a content list holds."""
    assistant: dict[str, Any] = {"role": "assistant", "content": content}
    if refusal is not None:
        assistant["refusal"] = refusal
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}, assistant, {"role": "user", "content": "ok"}]

    result = _convert_params(CompletionParams(model_id="anthropic.claude-sonnet-4", messages=messages), {})

    if expected:
        assert result["messages"][1] == {"role": "assistant", "content": expected}
    else:
        # Nothing said and nothing called, so the turn is left out rather than sent empty.
        assert result["messages"] == [{"role": "user", "content": [{"text": "hi"}, {"text": "ok"}]}]
    _validate_converse(result)


@pytest.mark.parametrize(
    "content",
    [
        {"type": "text", "text": "Hello!"},
        5,
        ["Hello!"],
        [{"type": "text", "text": None}],
        [{"type": "refusal", "refusal": None}],
    ],
)
def test_convert_messages_refuses_assistant_content_it_cannot_convert(content: Any) -> None:
    """A shape that cannot be replayed is refused, instead of dropping the turn from the prompt."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "ok"},
    ]
    with pytest.raises(InvalidRequestError, match="Assistant message"):
        _convert_messages(messages)


def test_convert_messages_refuses_an_assistant_refusal_that_is_not_a_string() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "refusal": 5},
    ]
    with pytest.raises(InvalidRequestError, match="refusal"):
        _convert_messages(messages)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"temp": 18}', [{"json": {"temp": 18}}]),
        ("18 degrees", [{"text": "18 degrees"}]),
        ('[{"name": "README.md"}]', [{"text": '[{"name": "README.md"}]'}]),
        ('"done"', [{"text": '"done"'}]),
        ("18", [{"text": "18"}]),
        ("null", [{"text": "null"}]),
    ],
)
def test_convert_messages_sends_string_tool_result_as_json_or_text(
    content: str, expected: list[dict[str, Any]]
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": content},
    ]
    _, formatted_messages = _convert_messages(messages)

    assert formatted_messages[-1] == {
        "role": "user",
        "content": [{"toolResult": {"toolUseId": "t1", "content": expected}}],
    }


def test_convert_params_sends_tool_result_image_part_as_image_block() -> None:
    image_bytes = b"chart bytes"
    data_uri = f"data:image/png;base64,{base64.b64encode(image_bytes).decode()}"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "plot it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "plot", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "content": [{"type": "text", "text": "done"}, {"type": "image_url", "image_url": {"url": data_uri}}],
        },
    ]
    result = _convert_params(CompletionParams(model_id="anthropic.claude-sonnet-4", messages=messages), {})

    assert result["messages"][-1]["content"] == [
        {
            "toolResult": {
                "toolUseId": "t1",
                "content": [{"text": "done"}, {"image": {"format": "png", "source": {"bytes": image_bytes}}}],
            }
        }
    ]
    service_model = botocore.session.get_session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    validate_parameters(result, service_model.operation_model("Converse").input_shape)  # type: ignore[no-untyped-call]


def _bedrock_stop_reasons() -> tuple[str, ...]:
    """Every stopReason the Converse API can return, read from the installed botocore service model.

    Reading the enum out of the service model rather than hardcoding it means a botocore upgrade
    that adds a stop reason fails the parametrized tests below instead of silently defaulting the
    new reason to "stop".
    """
    service_model = botocore.session.Session().get_service_model("bedrock-runtime")  # type: ignore[no-untyped-call]
    return tuple(service_model.shape_for("StopReason").enum)


_EXPECTED_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "malformed_model_output": "stop",
    "malformed_tool_use": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
}


@pytest.mark.parametrize("stop_reason", _bedrock_stop_reasons())
def test_convert_response_maps_every_bedrock_stop_reason(stop_reason: str) -> None:
    """Every stopReason the Converse API can return needs an explicit OpenAI finish_reason.

    An unmapped one falls back to "stop", which tells callers the model answered normally when it
    was actually blocked by a guardrail or ran out of context.
    """
    assert stop_reason in _EXPECTED_FINISH_REASONS, (
        f"New Bedrock stop reason {stop_reason!r} needs a finish_reason mapping."
    )

    response: dict[str, Any] = {
        "output": {"message": {"content": [{"text": "Hello!"}]}},
        "stopReason": stop_reason,
    }

    result = _convert_response(response)

    assert result.choices[0].finish_reason == _EXPECTED_FINISH_REASONS[stop_reason]


@pytest.mark.parametrize("stop_reason", _bedrock_stop_reasons())
def test_streaming_chunk_maps_every_bedrock_stop_reason(stop_reason: str) -> None:
    """The streaming path must agree with the non-streaming one on every stopReason."""
    result = _create_openai_chunk_from_aws_chunk({"messageStop": {"stopReason": stop_reason}}, "test-model")

    assert result is not None
    assert result.choices[0].finish_reason == _EXPECTED_FINISH_REASONS[stop_reason]


def test_convert_response_without_stop_reason_finishes_as_stop() -> None:
    """A response with no stopReason at all still needs a valid finish_reason."""
    response: dict[str, Any] = {"output": {"message": {"content": [{"text": "Hello!"}]}}}

    result = _convert_response(response)

    assert result.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "stop"), [("us.anthropic.claude-sonnet-4-20250514-v1:0", None), (_QWEN_CODER, "cannot")]
)
async def test_guardrail_blocked_structured_output_raises_content_filter_error(model_id: str, stop: str | None) -> None:
    """A guardrail block on a structured-output call must reach the caller as a typed error.

    While guardrail_intervened mapped to "stop", the content_filter guard in
    AnyLLM.acompletion never fired and the guardrail's blocked-message prose was handed to the
    JSON parser instead, so callers saw a pydantic ValidationError from an unrelated layer.
    """
    custom_client = Mock()
    custom_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Sorry, I cannot answer that."}]}},
        "stopReason": "guardrail_intervened",
    }

    provider = BedrockProvider(client=custom_client)

    with pytest.raises(ContentFilterFinishReasonError):
        await provider.acompletion(
            model=model_id,
            messages=[{"role": "user", "content": "Hello"}],
            response_format=_City,
            stop=stop,
        )


def _foundation_model(model_id: str, inference_types: list[str] | None) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "modelArn": f"arn:aws:bedrock:us-east-1::foundation-model/{model_id}",
        "modelId": model_id,
    }
    if inference_types is not None:
        summary["inferenceTypesSupported"] = inference_types
    return summary


def _inference_profile(profile_id: str, model_id: str) -> dict[str, Any]:
    return {
        "inferenceProfileName": profile_id,
        "inferenceProfileArn": f"arn:aws:bedrock:us-east-1:123456789012:inference-profile/{profile_id}",
        "inferenceProfileId": profile_id,
        "models": [
            {"modelArn": f"arn:aws:bedrock:us-east-1::foundation-model/{model_id}"},
            {"modelArn": f"arn:aws:bedrock:us-west-2::foundation-model/{model_id}"},
        ],
        "status": "ACTIVE",
        "type": "SYSTEM_DEFINED",
    }


@contextmanager
def _stubbed_control_client() -> Iterator[tuple[BedrockProvider, Any]]:
    """Yield a provider whose control-plane client is a real ``bedrock`` client under a ``Stubber``."""
    control_client = boto3.client(  # type: ignore[no-untyped-call]
        "bedrock",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",  # noqa: S106
    )
    provider = BedrockProvider(client=Mock(), control_client=control_client)
    with Stubber(control_client) as stubber:  # type: ignore[no-untyped-call]
        yield provider, stubber
        stubber.assert_no_pending_responses()


@pytest.mark.asyncio
async def test_list_models_keeps_on_demand_foundation_models_and_drops_profile_only_ones() -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response(
            "list_foundation_models",
            {
                "modelSummaries": [
                    _foundation_model("amazon.nova-pro-v1:0", ["ON_DEMAND"]),
                    _foundation_model("moonshotai.kimi-k3", ["INFERENCE_PROFILE"]),
                    _foundation_model("amazon.titan-tg1-large", ["PROVISIONED"]),
                ]
            },
            {},
        )
        stubber.add_response(
            "list_inference_profiles", {"inferenceProfileSummaries": []}, {"typeEquals": "SYSTEM_DEFINED"}
        )

        models = await provider.alist_models()

    assert [model.id for model in models] == ["amazon.nova-pro-v1:0"]


@pytest.mark.asyncio
async def test_list_models_drops_foundation_model_without_reported_inference_types() -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response(
            "list_foundation_models",
            {"modelSummaries": [_foundation_model("amazon.nova-pro-v1:0", None)]},
            {},
        )
        stubber.add_response(
            "list_inference_profiles", {"inferenceProfileSummaries": []}, {"typeEquals": "SYSTEM_DEFINED"}
        )

        models = await provider.alist_models()

    assert models == []


@pytest.mark.asyncio
async def test_list_models_includes_system_defined_inference_profiles() -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response(
            "list_foundation_models",
            {"modelSummaries": [_foundation_model("moonshotai.kimi-k3", ["INFERENCE_PROFILE"])]},
            {},
        )
        stubber.add_response(
            "list_inference_profiles",
            {
                "inferenceProfileSummaries": [
                    _inference_profile("us.moonshotai.kimi-k3", "moonshotai.kimi-k3"),
                    _inference_profile("global.moonshotai.kimi-k3", "moonshotai.kimi-k3"),
                ]
            },
            {"typeEquals": "SYSTEM_DEFINED"},
        )

        models = await provider.alist_models()

    assert [model.id for model in models] == ["us.moonshotai.kimi-k3", "global.moonshotai.kimi-k3"]
    assert all(model.owned_by == "aws" for model in models)


@pytest.mark.asyncio
async def test_list_models_follows_inference_profile_pagination() -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response("list_foundation_models", {"modelSummaries": []}, {})
        stubber.add_response(
            "list_inference_profiles",
            {
                "inferenceProfileSummaries": [_inference_profile("us.moonshotai.kimi-k3", "moonshotai.kimi-k3")],
                "nextToken": "page-2",
            },
            {"typeEquals": "SYSTEM_DEFINED"},
        )
        stubber.add_response(
            "list_inference_profiles",
            {"inferenceProfileSummaries": [_inference_profile("us.amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0")]},
            {"typeEquals": "SYSTEM_DEFINED", "nextToken": "page-2"},
        )

        models = await provider.alist_models()

    assert [model.id for model in models] == ["us.moonshotai.kimi-k3", "us.amazon.nova-pro-v1:0"]


@pytest.mark.asyncio
async def test_list_models_applies_foundation_model_filters_to_inference_profiles() -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response(
            "list_foundation_models",
            {"modelSummaries": [_foundation_model("moonshotai.kimi-k3", ["INFERENCE_PROFILE"])]},
            {"byProvider": "moonshotai"},
        )
        stubber.add_response(
            "list_inference_profiles",
            {
                "inferenceProfileSummaries": [
                    _inference_profile("us.moonshotai.kimi-k3", "moonshotai.kimi-k3"),
                    _inference_profile("us.amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0"),
                ]
            },
            {"typeEquals": "SYSTEM_DEFINED"},
        )

        models = await provider.alist_models(byProvider="moonshotai")

    assert [model.id for model in models] == ["us.moonshotai.kimi-k3"]


@pytest.mark.asyncio
async def test_list_models_drops_profile_when_any_routed_model_fails_filters() -> None:
    mixed_profile = _inference_profile("us.mixed-router", "moonshotai.kimi-k3")
    mixed_profile["models"] = [
        {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/moonshotai.kimi-k3"},
        {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-pro-v1:0"},
    ]
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response(
            "list_foundation_models",
            {"modelSummaries": [_foundation_model("moonshotai.kimi-k3", ["INFERENCE_PROFILE"])]},
            {"byProvider": "moonshotai"},
        )
        stubber.add_response(
            "list_inference_profiles",
            {"inferenceProfileSummaries": [mixed_profile]},
            {"typeEquals": "SYSTEM_DEFINED"},
        )

        models = await provider.alist_models(byProvider="moonshotai")

    assert models == []


@pytest.mark.asyncio
async def test_list_models_without_profile_permission_returns_foundation_models_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response(
            "list_foundation_models",
            {"modelSummaries": [_foundation_model("amazon.nova-pro-v1:0", ["ON_DEMAND"])]},
            {},
        )
        stubber.add_client_error(
            "list_inference_profiles",
            service_error_code="AccessDeniedException",
            http_status_code=403,
            expected_params={"typeEquals": "SYSTEM_DEFINED"},
        )

        with caplog.at_level(logging.WARNING, logger="any_llm"):
            models = await provider.alist_models()

    assert [model.id for model in models] == ["amazon.nova-pro-v1:0"]
    assert "bedrock:ListInferenceProfiles" in caplog.text


@pytest.mark.asyncio
async def test_list_models_raises_other_inference_profile_errors() -> None:
    with _stubbed_control_client() as (provider, stubber):
        stubber.add_response("list_foundation_models", {"modelSummaries": []}, {})
        stubber.add_client_error(
            "list_inference_profiles",
            service_error_code="ThrottlingException",
            http_status_code=429,
            expected_params={"typeEquals": "SYSTEM_DEFINED"},
        )

        with pytest.raises(ClientError, match="ThrottlingException"):
            await provider.alist_models()


@pytest.mark.asyncio
async def test_list_models_runs_aws_calls_off_the_event_loop() -> None:
    event_loop_thread = threading.get_ident()
    calling_threads: list[int] = []

    def list_foundation_models(**kwargs: Any) -> dict[str, Any]:
        calling_threads.append(threading.get_ident())
        return {"modelSummaries": []}

    control_client = Mock()
    control_client.list_foundation_models.side_effect = list_foundation_models
    control_client.get_paginator.return_value.paginate.return_value = []
    provider = BedrockProvider(client=Mock(), control_client=control_client)

    await provider.alist_models()

    assert calling_threads
    assert event_loop_thread not in calling_threads


_CODE_TOOL = {
    "type": "function",
    "function": {
        "name": "code_execution",
        "description": "Run Python code.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    },
}
_LLAMA = "us.meta.llama3-3-70b-instruct-v1:0"
_LLAMA_TEXT_CALL = '{"type": "function", "name": "code_execution", "parameters": {"code": "print(1)"}}'
_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"


async def _converse_text(text: str, *, model_id: str = _LLAMA, **params: Any) -> Any:
    """Complete against a Converse response whose only block is ``text``, as Llama answers a tool call."""
    client = Mock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
    }
    provider = BedrockProvider(client=client)
    with patch.object(provider, "_profile_model_id", return_value="meta.llama3-3-70b-instruct-v1:0"):
        completion = await provider._acompletion(
            CompletionParams(model_id=model_id, messages=[{"role": "user", "content": "Run it"}], **params)
        )
    assert client.converse.call_args.kwargs["modelId"] == model_id
    return completion


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_LLAMA, _PROFILE_ARN])
async def test_llama_tool_call_written_as_text_becomes_a_tool_call(model_id: str) -> None:
    completion = await _converse_text(_LLAMA_TEXT_CALL, model_id=model_id, tools=[_CODE_TOOL])

    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    assert choice.message.tool_calls is not None
    (call,) = choice.message.tool_calls
    assert isinstance(call, ChatCompletionMessageFunctionToolCall)
    assert call.id
    assert call.function.name == "code_execution"
    assert json.loads(call.function.arguments) == {"code": "print(1)"}


@pytest.mark.asyncio
async def test_llama_tool_call_without_a_type_becomes_a_tool_call() -> None:
    completion = await _converse_text(
        '{"name": "code_execution", "parameters": {"code": "print(1)"}}', tools=[_CODE_TOOL]
    )

    assert completion.choices[0].finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "The digest is 3f2a.",
        '{"type": "function", "name": "web_search", "parameters": {"query": "x"}}',
        '{"name": "code_execution", "parameters": {"code": "print(1)"}, "note": "extra"}',
        '{"name": "code_execution", "parameters": "print(1)"}',
        '{"name": ["code_execution"], "parameters": {}}',
        '{"name": "code_execution", "parameters": {"x": NaN}}',
        '{"name": "code_execution", "parameters": {"x": 1e400}}',
        "[" * 100_000 + "]" * 100_000,
        f"Calling it now: {_LLAMA_TEXT_CALL}",
    ],
)
async def test_llama_text_that_is_not_one_declared_call_stays_the_answer(text: str) -> None:
    completion = await _converse_text(text, tools=[_CODE_TOOL])

    choice = completion.choices[0]
    assert choice.finish_reason == "stop"
    assert choice.message.content == text
    assert choice.message.tool_calls is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "params"),
    [
        (_LLAMA, {}),
        (_LLAMA, {"tools": [_CODE_TOOL], "tool_choice": "none"}),
        ("amazon.nova-lite-v1:0", {"tools": [_CODE_TOOL]}),
    ],
)
async def test_text_call_is_left_alone_without_tools_or_off_llama(model_id: str, params: dict[str, Any]) -> None:
    completion = await _converse_text(_LLAMA_TEXT_CALL, model_id=model_id, **params)

    choice = completion.choices[0]
    assert choice.finish_reason == "stop"
    assert choice.message.content == _LLAMA_TEXT_CALL
    assert choice.message.tool_calls is None


@pytest.mark.asyncio
async def test_llama_tool_use_block_is_returned_as_converse_gave_it() -> None:
    client = Mock()
    client.converse.return_value = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "tooluse_1", "name": "code_execution", "input": {"code": "1"}}}],
            }
        },
        "stopReason": "tool_use",
    }
    provider = BedrockProvider(client=client)

    completion = await provider._acompletion(
        CompletionParams(model_id=_LLAMA, messages=[{"role": "user", "content": "Run it"}], tools=[_CODE_TOOL])
    )

    assert isinstance(completion, ChatCompletion)
    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.tool_calls is not None
    assert [call.id for call in choice.message.tool_calls] == ["tooluse_1"]


@pytest.mark.parametrize("stop", [None, "", [], [""]])
def test_qwen_empty_stops_leave_an_ordinary_request_unchanged(stop: str | list[str] | None) -> None:
    result = _convert_params(
        CompletionParams(model_id=_QWEN_CODER, messages=[{"role": "user", "content": "Hi"}], stop=stop), {}
    )
    assert result == {"modelId": _QWEN_CODER, "messages": [{"role": "user", "content": [{"text": "Hi"}]}]}


def test_qwen_rejects_raw_stop_sequences_with_guidance() -> None:
    params = CompletionParams(model_id=_QWEN_CODER, messages=[{"role": "user", "content": "Hi"}])
    with pytest.raises(UnsupportedParameterError, match="Use `stop`"):
        _convert_params(params, {"inferenceConfig": {"stopSequences": ["END"]}})


def test_convert_params_leaves_stop_sequences_out_for_ergo() -> None:
    result = _convert_params(
        CompletionParams(model_id=_ERGO, messages=[{"role": "user", "content": "Hi"}], stop=["</block>"]), {}
    )

    assert "stopSequences" not in result.get("inferenceConfig", {})


def _converse_provider(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> tuple[BedrockProvider, Mock]:
    client = Mock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 3, "outputTokens": 9, "totalTokens": 12},
    }
    return BedrockProvider(client=client), client


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_completion_is_cut_at_the_earliest_stop_sequence(model_id: str) -> None:
    provider, client = _converse_provider(
        [
            {"text": "<block>no</block> then <severity>low</severity> and more"},
            {"toolUse": {"toolUseId": "t1", "name": "f", "input": {}}},
        ],
        stop_reason="tool_use",
    )

    completion = await provider.acompletion(
        model=model_id, messages=[{"role": "user", "content": "Hi"}], stop=["</severity>", "</block>"]
    )

    assert "stopSequences" not in client.converse.call_args.kwargs.get("inferenceConfig", {})
    assert isinstance(completion, ChatCompletion)
    choice = completion.choices[0]
    assert choice.message.content == "<block>no"
    assert choice.message.tool_calls is None
    assert choice.finish_reason == "stop"
    assert completion.usage is not None
    assert completion.usage.completion_tokens == 9


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_local_stop_does_not_hide_a_blocked_completion(model_id: str) -> None:
    provider, _ = _converse_provider([{"text": "Blocked by guardrail"}], "guardrail_intervened")
    result = await provider.acompletion(model=model_id, messages=[{"role": "user", "content": "Hi"}], stop=" by")
    assert isinstance(result, ChatCompletion)
    assert result.choices[0].message.content == "Blocked"
    assert result.choices[0].finish_reason == "content_filter"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_completion_without_a_stop_sequence_in_its_text_is_kept(model_id: str) -> None:
    provider, _ = _converse_provider([{"text": "all of it"}])

    completion = await provider.acompletion(model=model_id, messages=[{"role": "user", "content": "Hi"}], stop="END")

    assert isinstance(completion, ChatCompletion)
    assert completion.choices[0].message.content == "all of it"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", ["us.amazon.nova-pro-v1:0", _OTHER_QWEN, "qwen.qwen3-coder-30b-a3b-v1:1"])
async def test_other_models_send_stop_sequences_and_are_not_cut(model_id: str) -> None:
    client = Mock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "a END b"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 3, "totalTokens": 6},
    }
    provider = BedrockProvider(client=client)

    completion = await provider.acompletion(model=model_id, messages=[{"role": "user", "content": "Hi"}], stop="END")

    assert client.converse.call_args.kwargs["inferenceConfig"]["stopSequences"] == ["END"]
    assert isinstance(completion, ChatCompletion)
    assert completion.choices[0].message.content == "a END b"


def _text_event(text: str) -> dict[str, Any]:
    return {"contentBlockDelta": {"delta": {"text": text}, "contentBlockIndex": 0}}


def _event_stream(events: list[dict[str, Any]]) -> Mock:
    event_stream = Mock()
    event_stream.__iter__ = Mock(
        return_value=iter(
            [
                {"messageStart": {"role": "assistant"}},
                *events,
                {"messageStop": {"stopReason": "end_turn"}},
                {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 9, "totalTokens": 12}}},
            ]
        )
    )
    return event_stream


async def _stream_with_stops(model_id: str, events: list[dict[str, Any]], stop: list[str]) -> list[ChatCompletionChunk]:
    event_stream = _event_stream(events)
    client = Mock()
    client.converse_stream.return_value = {"stream": event_stream, "ResponseMetadata": {"RequestId": "r1"}}
    provider = BedrockProvider(client=client)
    stream = await provider.acompletion(
        model=model_id, messages=[{"role": "user", "content": "Hi"}], stop=stop, stream=True
    )
    assert "stopSequences" not in client.converse_stream.call_args.kwargs.get("inferenceConfig", {})
    chunks = [chunk async for chunk in stream]
    event_stream.close.assert_called_once()
    return chunks


def _streamed_text(chunks: list[ChatCompletionChunk]) -> str:
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)


def _finish_reasons(chunks: list[ChatCompletionChunk]) -> list[str]:
    return [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices and chunk.choices[0].finish_reason]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_stream_is_cut_at_a_stop_sequence_split_across_chunks(model_id: str) -> None:
    chunks = await _stream_with_stops(
        model_id, [_text_event("<block>yes</bl"), _text_event("ock> trailing"), _text_event(" text")], ["</block>"]
    )

    assert _streamed_text(chunks) == "<block>yes"
    assert _finish_reasons(chunks) == ["stop"]
    assert any(chunk.usage is not None and chunk.usage.completion_tokens == 9 for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_stream_without_a_stop_sequence_says_everything_it_held(model_id: str) -> None:
    chunks = await _stream_with_stops(model_id, [_text_event("hello wor"), _text_event("ld")], ["</block>"])

    assert _streamed_text(chunks) == "hello world"
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_ergo_stream_says_held_text_before_a_tool_call() -> None:
    tool_start = {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "f"}}, "contentBlockIndex": 1}}
    chunks = await _stream_with_stops(_ERGO, [_text_event("Calling it"), tool_start], ["</block>"])

    tool_chunk = next(i for i, chunk in enumerate(chunks) if chunk.choices and chunk.choices[0].delta.tool_calls)
    assert _streamed_text(chunks[: tool_chunk + 1]) == "Calling it"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stop_sequences", [None, ["</block>"]])
async def test_qwen_messages_sends_schema_through_converse(stream: bool, stop_sequences: list[str] | None) -> None:
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    }
    text = '{"title":"Hi"}'
    parts = [text + "</bl", "ock> ignored"] if stop_sequences else [text]
    provider, client = _converse_provider([{"text": "".join(parts)}])
    client.converse_stream.return_value = {"stream": _event_stream([_text_event(part) for part in parts])}

    response = await provider.amessages(
        model=_QWEN_CODER,
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=64,
        output_format={"type": "json_schema", "schema": schema},
        stop_sequences=stop_sequences,
        stream=stream,
    )

    if stream:
        assert isinstance(response, AsyncIterator)
        assert [
            event.delta.text
            async for event in response
            if event.type == "content_block_delta" and event.delta.type == "text_delta"
        ] == [text]
        request = client.converse_stream.call_args.kwargs
    else:
        assert isinstance(response, ParsedMessage)
        assert response.parsed_output == {"title": "Hi"}
        request = client.converse.call_args.kwargs
    assert "toolConfig" not in request
    assert request["inferenceConfig"] == {"maxTokens": 64}
    text_format = request["outputConfig"]["textFormat"]
    assert text_format["type"] == "json_schema"
    assert json.loads(text_format["structure"]["jsonSchema"]["schema"]) == schema
    _validate_converse(request, stream=stream)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "reason", "stop", "error"),
    [
        ('{"name":"Paris"}', "end_turn", "Paris", ValidationError),
        ("not JSON", "end_turn", None, ValidationError),
        ('{"name":', "max_tokens", None, LengthFinishReasonError),
    ],
)
async def test_qwen_typed_output_rejects_incomplete_or_malformed_json(
    text: str, reason: str, stop: str | None, error: type[Exception]
) -> None:
    provider, _ = _converse_provider([{"text": text}], reason)
    with pytest.raises(error):
        await provider.acompletion(
            model=_QWEN_CODER, messages=[{"role": "user", "content": "Hi"}], response_format=_City, stop=stop
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_messages_with_stop_sequences_answer_up_to_the_stop(model_id: str) -> None:
    provider, client = _converse_provider([{"text": "<block>no</block> because"}])

    response = await provider.amessages(
        model=model_id, messages=[{"role": "user", "content": "Hi"}], max_tokens=64, stop_sequences=["</block>"]
    )

    assert "stopSequences" not in client.converse.call_args.kwargs.get("inferenceConfig", {})
    assert [block.text for block in response.content if block.type == "text"] == ["<block>no"]  # type: ignore[union-attr]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [_ERGO, _QWEN_CODER])
async def test_stream_waits_for_an_earlier_stop_sequence_to_complete(model_id: str) -> None:
    chunks = await _stream_with_stops(model_id, [_text_event("xABC"), _text_event("DE tail")], ["ABCDE", "BC"])

    assert _streamed_text(chunks) == "x"


@pytest.mark.asyncio
async def test_ergo_stream_takes_a_later_stop_once_the_earlier_one_cannot_complete() -> None:
    chunks = await _stream_with_stops(_ERGO, [_text_event("xABC"), _text_event("Z tail")], ["ABCDE", "BC"])

    assert _streamed_text(chunks) == "xA"
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_ergo_stream_takes_a_held_stop_when_the_answer_finishes() -> None:
    chunks = await _stream_with_stops(_ERGO, [_text_event("xABC")], ["ABCDE", "BC"])

    assert _streamed_text(chunks) == "xA"
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_ergo_stream_takes_a_held_stop_when_a_tool_call_starts() -> None:
    tool_start = {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "f"}}, "contentBlockIndex": 1}}
    chunks = await _stream_with_stops(_ERGO, [_text_event("xABC"), tool_start], ["ABCDE", "BC"])

    assert _streamed_text(chunks) == "xA"
    assert not any(chunk.choices and chunk.choices[0].delta.tool_calls for chunk in chunks)
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_closing_a_cut_ergo_stream_closes_the_source() -> None:
    closed = False

    async def source() -> AsyncIterator[ChatCompletionChunk]:
        nonlocal closed
        try:
            for text in ("one", "two"):
                yield ChatCompletionChunk.model_validate(
                    {
                        "id": "c",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": _ERGO,
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                    }
                )
        finally:
            closed = True

    cut = _cut_stream_at_stop_sequence(source(), ["END"])
    await anext(cut)
    await cut.aclose()

    assert closed


@pytest.mark.asyncio
async def test_closing_a_cut_ergo_stream_before_reading_closes_the_source() -> None:
    source = AsyncMock()
    source.__aiter__.return_value = source

    cut = _cut_stream_at_stop_sequence(source, ["END"])
    assert aiter(cut) is cut
    await cut.aclose()

    source.aclose.assert_awaited_once()
    source.__anext__.assert_not_called()


@pytest.mark.parametrize(
    ("cache_usage", "expected_cached", "expected_prompt"),
    [
        ({}, None, 20),
        ({"cacheReadInputTokens": None}, None, 20),
        ({"cacheReadInputTokens": 0}, 0, 20),
        ({"cacheReadInputTokens": 80}, 80, 100),
    ],
)
def test_usage_preserves_reported_cached_tokens(
    cache_usage: dict[str, int | None], expected_cached: int | None, expected_prompt: int
) -> None:
    usage_data = {"inputTokens": 20, "outputTokens": 5, **cache_usage}

    response = _convert_response({"output": {"message": {"content": [{"text": "Hi"}]}}, "usage": usage_data})
    chunk = _create_openai_chunk_from_aws_chunk({"metadata": {"usage": usage_data}}, "test-model", {})

    assert chunk is not None
    for usage in (response.usage, chunk.usage):
        assert usage is not None
        assert usage.prompt_tokens == expected_prompt
        assert usage.total_tokens == expected_prompt + 5
        if expected_cached is None:
            assert usage.prompt_tokens_details is None
        else:
            assert usage.prompt_tokens_details is not None
            assert usage.prompt_tokens_details.cached_tokens == expected_cached
