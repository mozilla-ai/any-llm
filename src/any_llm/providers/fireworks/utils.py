# mypy: disable-error-code="union-attr"
from typing import Any

from fireworks.types.chat import ChatCompletionChunk as FireworksChatCompletionChunk
from fireworks.types.chat import CompletionCreateResponse as FireworksChatCompletion
from openai.types.responses import ResponseOutputText

from any_llm.providers.openai.utils import _normalize_openai_dict_response
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, Reasoning
from any_llm.types.rerank import RerankResponse, RerankResult, RerankUsage
from any_llm.types.responses import Response
from any_llm.utils.reasoning import normalize_reasoning_from_provider_fields_and_xml_tags


def extract_reasoning_from_response(response: Response) -> Response:
    """Extract XML-tagged reasoning from a Fireworks response and set the reasoning field.

    Fireworks Responses API may include reasoning content within tags such as
    <think></think>. Parsing is delegated to
    normalize_reasoning_from_provider_fields_and_xml_tags so this provider keeps the same
    semantics as every other one: every tagged block is collected, and the surrounding
    content is preserved rather than truncated to whatever follows the last closing tag.

    Args:
        response: The Response object to process

    Returns:
        The modified Response object with reasoning extracted
    """
    if response.reasoning:
        return response

    # Only a message item has content; a response ending in a tool call has none, and a refusal has no text.
    if not response.output or not hasattr(response.output[-1], "content") or not response.output[-1].content:
        return response

    content_item = response.output[-1].content[0]
    if not isinstance(content_item, ResponseOutputText):
        return response

    message: dict[str, Any] = {"content": content_item.text}
    normalize_reasoning_from_provider_fields_and_xml_tags(message)

    reasoning = message.get("reasoning")
    reasoning_text = reasoning.get("content") if isinstance(reasoning, dict) else None
    if reasoning_text:
        response.reasoning = Reasoning(content=reasoning_text)  # type: ignore[assignment]

    content_item.text = message["content"]

    return response


def convert_fireworks_rerank_response(response: dict[str, Any]) -> RerankResponse:
    """Convert a Fireworks `/rerank` JSON body to a normalized RerankResponse.

    Fireworks returns no response ID, so `RerankResponse.id` stays None.
    """
    results = [RerankResult(index=item["index"], relevance_score=item["relevance_score"]) for item in response["data"]]
    # Defensive: Fireworks returns sorted but re-sort to guarantee the docstring contract
    results.sort(key=lambda r: r.relevance_score, reverse=True)

    usage = response.get("usage")
    return RerankResponse(
        model=response.get("model"),
        results=results,
        usage=RerankUsage(total_tokens=usage.get("total_tokens")) if usage is not None else None,
    )


def convert_fireworks_chat_completion(response: FireworksChatCompletion) -> ChatCompletion:
    """Convert a Fireworks SDK chat completion to a ChatCompletion.

    Only the fields Fireworks sent are dumped, so SDK-only fields left unset do not surface as
    None-valued extras. `reasoning_content` is moved to `reasoning`.
    """
    data = response.model_dump(exclude_unset=True, warnings=False)
    data["object"] = "chat.completion"
    return ChatCompletion.model_validate(_normalize_openai_dict_response(data))


def convert_fireworks_chat_completion_chunk(chunk: FireworksChatCompletionChunk) -> ChatCompletionChunk:
    """Convert a Fireworks SDK streaming chunk to a ChatCompletionChunk."""
    data = chunk.model_dump(exclude_unset=True, warnings=False)
    data["object"] = "chat.completion.chunk"
    return ChatCompletionChunk.model_validate(_normalize_openai_dict_response(data))
