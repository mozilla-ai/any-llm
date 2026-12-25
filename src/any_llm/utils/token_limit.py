import logging

from any_llm.types.completion import CompletionParams

logger = logging.getLogger(__name__)


def resolve_output_token_limit_values(
    max_tokens: int | None,
    max_completion_tokens: int | None,
) -> int | None:
    """Resolve the output token limit from raw OpenAI field values.

    ``max_completion_tokens`` supersedes ``max_tokens`` when both are set, as it does for the
    OpenAI-compatible providers. Use this where the limit arrives as body fields, such as batch
    JSONL entries, rather than a ``CompletionParams``.
    """
    if max_completion_tokens is None:
        return max_tokens
    if max_tokens is not None and max_tokens != max_completion_tokens:
        logger.warning(
            "Ignoring max_tokens (%s) in favor of max_completion_tokens (%s).",
            max_tokens,
            max_completion_tokens,
        )
    return max_completion_tokens


def resolve_output_token_limit(params: CompletionParams) -> int | None:
    """Return the output token limit for providers that name it themselves.

    ``max_completion_tokens`` is the OpenAI name for the limit and supersedes ``max_tokens``, so it
    wins when both are set, as it does for the OpenAI-compatible providers.
    """
    return resolve_output_token_limit_values(
        max_tokens=params.max_tokens,
        max_completion_tokens=params.max_completion_tokens,
    )
