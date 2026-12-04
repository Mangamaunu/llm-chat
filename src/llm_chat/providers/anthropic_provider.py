import httpx2
from anthropic import Anthropic, APIError, APIStatusError, APIConnectionError

from ..core.error import LLMError, ConnectionFailed, RateLimited, BadRequest, Overloaded, ServerError, retry_after
from ..core.provider import (
    ChatRequest, Message, Stop, TextDelta, ToolCall, ToolSpec, Usage, decode_arguments, ContentBlock, TextBlock,
    ToolResult,
)

_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)

_STOP_REASONS = {
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "context_full",
    "refusal": "refusal",
}


class AnthropicProvider:
    """Provider for the Anthropic Messages API."""

    # Current Claude models reject sampling parameters with a 400.
    supports_temperature = False

    def __init__(self, api_key: str):
        self._client = Anthropic(api_key=api_key, max_retries=0)

    def stream(self, request: ChatRequest):
        extra = {}
        if request.tools:
            extra["tools"] = [_tool(t) for t in request.tools]
        try:
            stream = self._client.messages.create(
                max_tokens=request.max_tokens,
                system=request.system,
                messages=[_message(m) for m in request.messages],
                model=request.model,
                stream=True,
                cache_control={"type": "ephemeral"},
                **extra,
            )
            yield from _events(stream)
        except APIError as ex:
            raise _to_llm_error(ex) from ex
        except httpx2.TransportError as ex:
            # Network failure while reading the stream; the SDK only wraps
            # these while sending the request.
            raise ConnectionFailed(f"Connection lost: {ex}") from ex


def _events(stream):
    """Text deltas as they come; a tool call once its block (and so its JSON arguments) is complete."""
    tool_blocks: dict[int, tuple[str, str, list[str]]] = {}
    for event in stream:
        if event.type == "message_start":
            yield _usage(event.message.usage)
        elif event.type == "message_delta":
            yield _usage(event.usage)
            yield Stop(_STOP_REASONS.get(event.delta.stop_reason, "end_turn"))
        elif event.type == "content_block_start" and event.content_block.type == "tool_use":
            tool_blocks[event.index] = (event.content_block.id, event.content_block.name, [])
        elif event.type == "content_block_delta":
            if event.delta.type == "text_delta":
                yield TextDelta(event.delta.text)
            elif event.delta.type == "input_json_delta":
                tool_blocks[event.index][2].append(event.delta.partial_json)
        elif event.type == "content_block_stop" and event.index in tool_blocks:
            call_id, name, parts = tool_blocks.pop(event.index)
            yield ToolCall(call_id, name, decode_arguments(name, "".join(parts)))


def _message(message: Message) -> dict:
    # A single text block is sent as a plain string, the same as before.
    if len(message.content) == 1 and isinstance(message.content[0], TextBlock):
        return {"role": message.role, "content": message.content[0].text}
    return {"role": message.role, "content": [_block(b) for b in message.content]}


def _block(block: ContentBlock) -> dict:
    match block:
        case TextBlock(text=text):
            return {"type": "text", "text": text}
        case ToolCall(id=call_id, name=name, arguments=arguments):
            return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
        case ToolResult(call_id=call_id, content=content, is_error=is_error):
            return {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": is_error}


def _tool(spec: ToolSpec) -> dict:
    return {"name": spec.name, "description": spec.description, "input_schema": spec.parameters}


def _to_llm_error(ex: APIError) -> LLMError:
    if isinstance (ex, APIConnectionError):
        return ConnectionFailed(ex.message, retry_after=retry_after(ex))

    elif isinstance (ex, APIStatusError) and ex.status_code == 429:
        return RateLimited(ex.message, retry_after=retry_after(ex))
    elif _error_type(ex) == "rate_limit_error":
        return RateLimited(ex.message, retry_after=retry_after(ex))

    elif isinstance(ex, APIStatusError) and ex.status_code == 529:
        return Overloaded(ex.message, retry_after=retry_after(ex))

    elif _error_type(ex) == "overloaded_error":
        return Overloaded(ex.message, retry_after=retry_after(ex))

    elif (isinstance(ex, APIStatusError) and ex.status_code >= 500) or _error_type(ex) == "api_error":
        return ServerError(ex.message, retry_after=retry_after(ex))

    else:
        return BadRequest(ex.message, retry_after=retry_after(ex))


def _error_type(exc: APIStatusError) -> str | None:
    body = exc.body
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return err.get("type")
    return None


def _usage(source) -> Usage:
    """The token counts present in an API usage object; message_delta, for example, may leave input out."""
    return Usage(**{name: getattr(source, name, None) for name in _USAGE_FIELDS})

