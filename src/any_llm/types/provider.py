from pydantic import BaseModel

from any_llm.constants import ProviderTier
from any_llm.types.files import FileOperation


class ProviderMetadata(BaseModel):
    name: str
    tier: ProviderTier = ProviderTier.COMMUNITY
    """Support tier. Defaults to community, so a provider is only advertised as
    verified once it is listed in VERIFIED_PROVIDERS."""
    env_key: str
    env_api_base: str | None
    doc_url: str
    streaming: bool
    reasoning: bool
    completion: bool
    embedding: bool
    embedding_image: bool = False
    embedding_audio: bool = False
    embedding_video: bool = False
    moderation: bool
    responses: bool
    image: bool
    pdf: bool
    class_name: str
    list_models: bool
    messages: bool
    messages_native: bool = False
    batch_completion: bool
    image_generation: bool = False
    image_edit: bool = False
    audio_transcription: bool = False
    audio_speech: bool = False
    rerank: bool = False
    decide: bool = False
    """Whether the provider implements the decide API (`decide`/`adecide`)."""
    video_generation: bool = False
    """Whether the provider implements the video API (`video_generation`/`retrieve_video`)."""

    files: bool = False
    file_operations: tuple[FileOperation, ...] = ()
