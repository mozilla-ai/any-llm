from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI
from typing_extensions import override

from any_llm.exceptions import MissingApiKeyError
from any_llm.providers.openai.base import BaseOpenAIProvider

if TYPE_CHECKING:
    from google.auth.credentials import Credentials

MISSING_PACKAGES_ERROR = None
try:
    import google.auth
    from google.auth.transport.requests import Request
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


class VertexaimetaProvider(BaseOpenAIProvider):
    """Meta's models (Muse) on Google Cloud Vertex AI, through Meta's Responses API.

    Vertex serves these models only on the Meta publisher's OpenAI-compatible endpoint, and only its
    Responses API. Authentication uses Google Cloud Application Default Credentials (ADC), loaded at the
    first request; requires the `GOOGLE_CLOUD_PROJECT` environment variable or a `project_id` argument.
    """

    PROVIDER_NAME = "vertexaimeta"
    ENV_API_KEY_NAME = ""  # Vertex AI uses GCP ADC, not an API key
    ENV_API_BASE_NAME = "VERTEXAI_META_API_BASE"
    PROVIDER_DOCUMENTATION_URL = (
        "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/meta"
    )
    PROMPT_CACHE_KEY_SUPPORT = "supported"

    SUPPORTS_COMPLETION_STREAMING = False
    SUPPORTS_COMPLETION = False
    SUPPORTS_COMPLETION_N = False
    SUPPORTS_RESPONSES = True
    SUPPORTS_COMPLETION_IMAGE = False
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = False
    SUPPORTS_MODERATION = False
    SUPPORTS_LIST_MODELS = False

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    _credentials: Credentials | None = None

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        return api_key

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        project_id = kwargs.pop("project_id", None) or os.getenv("GOOGLE_CLOUD_PROJECT")
        region = kwargs.pop("region", None) or os.getenv("GOOGLE_CLOUD_LOCATION", "global")
        if not project_id:
            raise MissingApiKeyError(self.PROVIDER_NAME, "GOOGLE_CLOUD_PROJECT")
        host = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
        # A given api_key is a bearer token minted elsewhere; otherwise the SDK asks for a fresh ADC token per request.
        self.client = AsyncOpenAI(
            base_url=api_base or f"https://{host}/v1/projects/{project_id}/locations/{region}/publishers/meta/v1",
            api_key=api_key or self._access_token,
            **kwargs,
        )

    async def _access_token(self) -> str:
        """Return the ADC access token, refreshing it in a worker thread once it is expired or about to expire."""
        credentials = self._credentials
        if credentials is None:
            adc: tuple[Credentials, str | None] = await asyncio.to_thread(google.auth.default, scopes=_SCOPES)
            credentials = self._credentials = adc[0]
        if not credentials.valid:
            await asyncio.to_thread(credentials.refresh, Request())
        return str(credentials.token)
