import json
from typing import Any, Literal, cast

from azure.ai.inference.models import (
    ChatCompletions,
    EmbeddingsResult,
    JsonSchemaFormat,
    ModelInfo,
    StreamingChatCompletionsUpdate,
)

from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageToolCall,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    ChunkChoice,
    CreateEmbeddingResponse,
    Embedding,
    Function,
    Usage,
)
from any_llm.types.model import Model
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type
from any_llm.utils.usage import completion_usage_from_dict


def _convert_response_format(
    response_format: type | dict[str, Any],
) -> JsonSchemaFormat | str | Any:
    """Convert structured type or dict to Azure JsonSchemaFormat."""
    if not is_structured_output_type(response_format):
        if not isinstance(response_format, dict):
            err_msg = "Response format must be a structured type (Pydantic model, dataclass) or a dict"
            raise ValueError(err_msg)
        json_schema: dict[str, Any] = response_format.get("json_schema", {})

        if not json_schema or "schema" not in json_schema:
            err_msg = "Response format must be a structured type or a dict with a json_schema key containing a schema"
            raise ValueError(err_msg)
        return JsonSchemaFormat(
            name=json_schema.get("name", ""),
            schema=json_schema["schema"],
            description=json_schema.get("description", ""),
            strict=json_schema.get("strict", True),
        )

    schema = get_json_schema(response_format)
    # Azure requires additionalProperties to be false for structured output
    schema["additionalProperties"] = False

    # Ensure all nested objects also have additionalProperties: false
    def add_additional_properties_false(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "object" and "properties" in obj:
                obj["additionalProperties"] = False
            for value in obj.values():
                add_additional_properties_false(value)
        elif isinstance(obj, list):
            for item in obj:
                add_additional_properties_false(item)

    add_additional_properties_false(schema)

    return JsonSchemaFormat(
        name=response_format.__name__,
        description=schema.get("description", f"Schema for {response_format.__name__}"),
        schema=schema,
        strict=True,
    )


def _convert_response(response_data: ChatCompletions) -> ChatCompletion:
    """Convert Azure response to OpenAI ChatCompletion format directly."""
    choice_data = response_data.choices[0]
    message_data = choice_data.message

    # Convert tool calls
    tool_calls: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] | None = None
    if message_data.tool_calls:
        tool_calls_list: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] = []
        for tc in message_data.tool_calls:
            func = tc.function
            tool_calls_list.append(
                ChatCompletionMessageFunctionToolCall(
                    id=tc.id,
                    type="function",
                    function=Function(name=func.name if func else "", arguments=func.arguments if func else ""),
                )
            )
        tool_calls = tool_calls_list

    # Usage
    usage = completion_usage_from_dict(response_data.usage) if response_data.usage else None

    message = ChatCompletionMessage(
        role="assistant",
        content=message_data.content,
        tool_calls=tool_calls,
    )

    choice = Choice(
        index=choice_data.index,
        finish_reason=cast(
            "Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']", choice_data.finish_reason
        ),
        message=message,
    )

    return ChatCompletion(
        id=response_data.id,
        model=response_data.model,
        created=int(response_data.created.timestamp()),
        object="chat.completion",
        choices=[choice],
        usage=usage,
    )


class _ToolCallIndexer:
    """Track the OpenAI ``index`` of each streamed tool call across the chunks of one stream.

    Used only when the service sends no ``index`` of its own. A call opens with a delta that carries
    its ``id`` and name, and the deltas that follow carry only more arguments (no id). A call therefore
    gets the next index when its id is new, and a delta without an id continues the call that came last.
    """

    def __init__(self) -> None:
        self._last_id: dict[int, str] = {}
        self._count: dict[int, int] = {}

    def index_for(self, choice_index: int, tool_call_id: str | None) -> int:
        count = self._count.get(choice_index, 0)
        if tool_call_id and tool_call_id != self._last_id.get(choice_index):
            self._last_id[choice_index] = tool_call_id
            self._count[choice_index] = count + 1
            return count
        return max(count - 1, 0)


def _create_openai_chunk_from_azure_chunk(
    azure_chunk: StreamingChatCompletionsUpdate, indexer: _ToolCallIndexer | None = None
) -> ChatCompletionChunk:
    """Convert an Azure AI Inference streaming chunk to OpenAI ChatCompletionChunk format.

    Pass the same ``indexer`` for every chunk of a stream so parallel tool calls keep distinct indexes.
    """
    if indexer is None:
        indexer = _ToolCallIndexer()
    openai_choices = []
    choices = azure_chunk.choices

    for choice in choices:
        delta = choice.delta
        # The last chunk of a stream carries the finish_reason with an empty delta ({}), which the
        # SDK model treats as falsy, so only a missing delta is skipped.
        if delta is None:
            continue

        delta_content = delta.content
        role_value = delta.role
        delta_role = None

        if role_value and role_value in ["developer", "system", "user", "assistant", "tool"]:
            delta_role = cast("Literal['developer', 'system', 'user', 'assistant', 'tool']", role_value)

        delta_tool_calls: list[ChoiceDeltaToolCall] | None = None
        if delta.tool_calls:
            delta_tool_calls = []
            for tool_call in delta.tool_calls:
                function_data = tool_call.function
                function = None
                if function_data:
                    function = ChoiceDeltaToolCallFunction(
                        name=function_data.name,
                        arguments=function_data.arguments,
                    )

                # The SDK model has no index field, but the raw mapping keeps the one the service sends
                # (Azure OpenAI sends one); the indexer covers a service that does not.
                wire_index = tool_call.get("index")
                index = wire_index if isinstance(wire_index, int) else indexer.index_for(choice.index, tool_call.id)
                delta_tool_calls.append(
                    ChoiceDeltaToolCall(
                        index=index,
                        id=tool_call.id,
                        type="function",
                        function=function,
                    )
                )

        openai_choice = ChunkChoice(
            index=choice.index,
            delta=ChoiceDelta(
                content=delta_content,
                role=delta_role,
                tool_calls=delta_tool_calls,
            ),
            finish_reason=cast(
                "Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']", choice.finish_reason
            )
            if choice.finish_reason
            else None,
        )
        openai_choices.append(openai_choice)

    usage = completion_usage_from_dict(azure_chunk.usage) if azure_chunk.usage else None

    return ChatCompletionChunk(
        id=azure_chunk.id,
        choices=openai_choices,
        created=int(azure_chunk.created.timestamp()),
        model=azure_chunk.model,
        object="chat.completion.chunk",
        usage=usage,
    )


def _create_openai_embedding_response_from_azure(
    azure_response: EmbeddingsResult,
) -> CreateEmbeddingResponse:
    """Convert an Azure AI Inference embedding response to OpenAI CreateEmbeddingResponse format."""
    data = azure_response.data
    model_name = azure_response.model
    usage_data = azure_response.usage

    openai_embeddings: list[Embedding] = []
    if isinstance(data, list):
        for embedding_data in data:
            embedding_vector = embedding_data.embedding
            index = embedding_data.index

            if isinstance(embedding_vector, str):
                try:
                    embedding_list = json.loads(embedding_vector)
                except (json.JSONDecodeError, TypeError):
                    embedding_list = None
                if isinstance(embedding_list, list):
                    openai_embedding = Embedding(embedding=embedding_list, index=index, object="embedding")
                else:
                    # Azure returns base64-encoded strings for encoding_format="base64".
                    # OpenAI's Embedding schema types `embedding` as list[float], so mirror
                    # apply_encoding_format() and attach the string with model_copy().
                    openai_embedding = Embedding(embedding=[], index=index, object="embedding").model_copy(
                        update={"embedding": embedding_vector}
                    )
            elif isinstance(embedding_vector, list):
                openai_embedding = Embedding(embedding=embedding_vector, index=index, object="embedding")
            else:
                openai_embedding = Embedding(embedding=[], index=index, object="embedding")

            openai_embeddings.append(openai_embedding)

    usage = Usage(
        prompt_tokens=usage_data.prompt_tokens,
        total_tokens=usage_data.total_tokens,
    )

    return CreateEmbeddingResponse(
        data=openai_embeddings,
        model=model_name,
        object="list",
        usage=usage,
    )


def _convert_model_info_to_list(model_info: ModelInfo) -> list[Model]:
    """Convert Azure's single-model /info response to a one-item OpenAI Model list.

    The Azure AI Inference SDK has no catalog-listing endpoint: ``get_model_info()`` only
    describes the single model deployed behind the caller's endpoint. Azure has no ``created``
    timestamp for a model, so it is reported as 0, matching the convention other providers
    without one (bedrock, cohere, gemini) already use.
    """
    return [
        Model(
            id=model_info.model_name,
            object="model",
            created=0,
            owned_by=model_info.model_provider_name,
        )
    ]
