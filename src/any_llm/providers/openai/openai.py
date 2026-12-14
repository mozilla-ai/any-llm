from typing import ClassVar

from any_llm.types.files import FileOperation

from .base import BaseOpenAIProvider
from .files import OpenAIFileMethods


class OpenaiProvider(OpenAIFileMethods, BaseOpenAIProvider):
    API_BASE = "https://api.openai.com/v1"

    ENV_API_KEY_NAME = "OPENAI_API_KEY"
    ENV_API_BASE_NAME = "OPENAI_BASE_URL"
    PROVIDER_NAME = "openai"
    PROVIDER_DOCUMENTATION_URL = "https://platform.openai.com/docs/api-reference"
    PROMPT_CACHE_KEY_SUPPORT = "supported"
    SUPPORTS_RESPONSES = True
    _MESSAGES_TOOLS_THINKING_VIA_RESPONSES = True
    # gpt-6-luna and gpt-6.1-terra reject function tools on Chat Completions unless the reasoning
    # effort is explicitly "none", so a tool request that leaves the effort at "auto" must send it.
    _TOOLS_REASONING_EFFORT = "none"
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = True
    SUPPORTS_IMAGE_GENERATION = True
    SUPPORTS_IMAGE_EDIT = True
    SUPPORTS_AUDIO_TRANSCRIPTION = True
    SUPPORTS_AUDIO_SPEECH = True
    # OpenAI's own Response is what the OpenResponses types approximate. Converting it drops the
    # fields they lack, such as usage.input_tokens_details.cache_write_tokens, which prices cache writes.
    _NORMALIZES_RESPONSES = False
    SUPPORTED_FILE_OPERATIONS: ClassVar[frozenset[FileOperation]] = frozenset(
        {"upload", "list", "retrieve", "download", "delete"}
    )
