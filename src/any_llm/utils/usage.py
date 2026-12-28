from collections.abc import Mapping
from typing import Any

from any_llm.types.completion import CompletionTokensDetails, CompletionUsage, PromptTokensDetails


def _reported_details(
    details: Mapping[str, Any] | None, model: type[PromptTokensDetails | CompletionTokensDetails]
) -> dict[str, Any]:
    """Keep non-null fields declared by the token details model, including zero counts."""
    if not details:
        return {}
    return {name: value for name, value in details.items() if name in model.model_fields and value is not None}


def completion_usage_from_dict(usage: Mapping[str, Any]) -> CompletionUsage:
    """Build CompletionUsage from an OpenAI-shaped usage dict, keeping reported token details.

    Provider SDKs often declare only the three token counts, so the details arrive as
    undeclared extras and are lost unless they are read from the dumped dict. A top-level
    ``cached_tokens`` is accepted where ``prompt_tokens_details.cached_tokens`` is missing.
    """
    prompt_details = _reported_details(usage.get("prompt_tokens_details"), PromptTokensDetails)
    if "cached_tokens" not in prompt_details and usage.get("cached_tokens") is not None:
        prompt_details["cached_tokens"] = usage["cached_tokens"]
    completion_details = _reported_details(usage.get("completion_tokens_details"), CompletionTokensDetails)
    return CompletionUsage(
        prompt_tokens=usage.get("prompt_tokens") or 0,
        completion_tokens=usage.get("completion_tokens") or 0,
        total_tokens=usage.get("total_tokens") or 0,
        prompt_tokens_details=PromptTokensDetails(**prompt_details) if prompt_details else None,
        completion_tokens_details=CompletionTokensDetails(**completion_details) if completion_details else None,
    )
