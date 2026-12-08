"""OpenAI ``encoding_format`` support for providers whose embedding API returns floats only."""

from __future__ import annotations

import base64
import mimetypes
import struct
from typing import TYPE_CHECKING, Any, Literal, cast

from any_llm.exceptions import InvalidRequestError, UnsupportedParameterError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from any_llm.types.completion import CreateEmbeddingResponse

EncodingFormat = Literal["float", "base64"]


def pop_encoding_format(kwargs: dict[str, Any], provider_name: str) -> EncodingFormat | None:
    """Remove ``encoding_format`` from ``kwargs`` so it never reaches a provider SDK that rejects it.

    The OpenAI SDK sends ``encoding_format="base64"`` on every ``embeddings.create`` call by default,
    so OpenAI-compatible callers routinely pass it. Pass the returned value to
    `apply_encoding_format` once the provider has returned its float vectors.
    """
    encoding_format = kwargs.pop("encoding_format", None)
    if encoding_format is None:
        return None
    if encoding_format in ("float", "base64"):
        return cast("EncodingFormat", encoding_format)
    parameter_name = f"encoding_format={encoding_format!r}"
    raise UnsupportedParameterError(parameter_name, provider_name, "Use 'float' or 'base64'.")


def apply_encoding_format(
    response: CreateEmbeddingResponse, encoding_format: EncodingFormat | None
) -> CreateEmbeddingResponse:
    """Encode each embedding the way OpenAI does for ``base64``: little-endian float32 bytes, base64."""
    if encoding_format != "base64":
        return response
    data = [item.model_copy(update={"embedding": _encode_vector(item.embedding)}) for item in response.data]
    return response.model_copy(update={"data": data})


def _encode_vector(vector: Sequence[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


_MODALITY_FLAGS = {
    "image": "SUPPORTS_EMBEDDING_IMAGE",
    "audio": "SUPPORTS_EMBEDDING_AUDIO",
    "video": "SUPPORTS_EMBEDDING_VIDEO",
}


def check_embedding_inputs(provider: Any, inputs: Any) -> None:
    """Reject embedding inputs the provider cannot take, before any request is sent.

    Plain strings need no flag. An element that is a list of content parts needs the matching
    ``SUPPORTS_EMBEDDING_*`` flag for each non-text part it holds.
    """
    if isinstance(inputs, str):
        return
    name = provider.PROVIDER_NAME
    if isinstance(inputs, dict):
        msg = "inputs must be a string or a list; wrap a single content part in a list inside the list"
        raise InvalidRequestError(msg, provider_name=name)
    supported = [modality for modality, flag in _MODALITY_FLAGS.items() if getattr(provider, flag)]
    for index, element in enumerate(inputs):
        if isinstance(element, str):
            continue
        if not isinstance(element, list):
            msg = f"inputs[{index}] must be a string or a list of content parts"
            raise InvalidRequestError(msg, provider_name=name)
        if not element:
            msg = f"inputs[{index}] is an empty list of content parts"
            raise InvalidRequestError(msg, provider_name=name)
        modalities = [_part_modality(part, index, name) for part in element]
        if not supported:
            parameter_name = f"inputs[{index}]"
            raise UnsupportedParameterError(parameter_name, name, "This provider embeds plain text only.")
        for modality in modalities:
            if modality is not None and modality not in supported:
                parameter_name = f"inputs[{index}] {modality} content"
                hint = f"Supported embedding inputs: text, {', '.join(supported)}."
                raise UnsupportedParameterError(parameter_name, name, hint)


def _part_modality(part: Any, index: int, provider_name: str) -> str | None:
    """Return the modality a content part needs, or None for text and for files of an unrecognised type."""
    part_type = part.get("type") if isinstance(part, dict) else None
    if part_type == "text":
        if not isinstance(part.get("text"), str):
            msg = f"inputs[{index}] has a text content part without a string 'text' field"
            raise InvalidRequestError(msg, provider_name=provider_name)
        return None
    if part_type == "image_url":
        image_url = part.get("image_url")
        if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
            msg = f"inputs[{index}] has an image_url content part: image_url.url is required"
            raise InvalidRequestError(msg, provider_name=provider_name)
        return "image"
    if part_type == "input_audio":
        return "audio"
    if part_type == "file":
        file = part.get("file")
        if not isinstance(file, dict):
            msg = f"inputs[{index}] has a file content part without a 'file' object"
            raise InvalidRequestError(msg, provider_name=provider_name)
        file_data = file.get("file_data")
        if isinstance(file_data, str) and file_data.startswith("data:"):
            mime_type = file_data[5:].split(";", 1)[0].split(",", 1)[0]
        else:
            mime_type = mimetypes.guess_type(str(file.get("filename") or file_data or ""))[0] or ""
        kind = mime_type.split("/", 1)[0]
        return kind if kind in _MODALITY_FLAGS else None
    msg = f"inputs[{index}] has a content part of unknown type {part_type!r}"
    raise InvalidRequestError(msg, provider_name=provider_name)
