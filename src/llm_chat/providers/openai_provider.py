import json
from urllib.parse import urlparse

from openai import OpenAI, APIError, APIConnectionError, RateLimitError, APIStatusError

from ..core.error import LLMError, ConnectionFailed, RateLimited, BadRequest, ServerError, retry_after
from ..core.provider import ChatRequest, Message, Stop, TextDelta, ToolCall, ToolSpec, Usage, decode_arguments, \
    ToolResult

_FINISH_REASONS = {
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAiProvider:
    """Provider for the OpenAI Chat Completions API and compatible servers such as Ollama.

    Ollama ignores the API key, but the OpenAI SDK requires one to be set.
    """

    supports_temperature = True

    def __init__(self, base_url: str, api_key: str):
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self._limit_param = "max_tokens" if _is_local(base_url) else "max_completion_tokens"

    def stream(self, request: ChatRequest):
        # The OpenAI API takes the system prompt as the first message.
        messages = [{"role": "system", "content": request.system}] if request.system else []
        for message in request.messages:
            messages.extend(_messages(message))

        extra = {}
        if request.temperature is not None:
            extra["temperature"] = request.temperature
        if request.tools:
            extra["tools"] = [_tool(t) for t in request.tools]

        try:
            stream = self._client.chat.completions.create(
                model=request.model,
                messages=messages,
                **{self._limit_param: request.max_tokens},
                **extra,
                stream=True,
                stream_options={"include_usage": True},
            )
            yield from _events(stream)
        except APIError as ex:
            raise _to_llm_error(ex) from ex


def _events(stream):
    """Text deltas as they come; tool calls when the model has finished, since their arguments arrive in pieces."""
    calls: dict[int, dict] = {}
    for chunk in stream:
        # With include_usage, the last chunk has the token counts and no choices.
        if chunk.usage is not None:
            yield _usage(chunk.usage)
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            yield TextDelta(choice.delta.content)
        for part in getattr(choice.delta, "tool_calls", None) or ():
            call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": []})
            if part.id:
                call["id"] = part.id
            if part.function is not None:
                if part.function.name:
                    call["name"] = part.function.name
                if part.function.arguments:
                    call["arguments"].append(part.function.arguments)
        if choice.finish_reason:
            yield from _tool_calls(calls)
            yield Stop(_FINISH_REASONS.get(choice.finish_reason, "end_turn"))
    yield from _tool_calls(calls)


def _tool_calls(calls: dict[int, dict]):
    """The collected tool calls, in order; empties `calls`. Some servers send no call id, so one is made up."""
    for index in sorted(calls):
        call = calls[index]
        yield ToolCall(call["id"] or f"call_{index}", call["name"],
                       decode_arguments(call["name"], "".join(call["arguments"])))
    calls.clear()


def _messages(message: Message) -> list[dict]:
    """One history message as API messages.

    Each tool result is a message of its own. They come before the user's text, because
    OpenAI wants the tool answers right after the assistant message with tool_calls.
    """
    if message.role == "assistant":
        return [_assistant(message)]
    results = [_tool_message(r) for r in message.tool_results]
    text = [{"role": "user", "content": message.text}] if message.text or not results else []
    return results + text


def _assistant(message: Message) -> dict:
    """Without tool_calls when there are none: some compatible servers reject an empty list."""
    result = {"role": "assistant", "content": message.text or None}
    if message.tool_calls:
        result["tool_calls"] = [_call(c) for c in message.tool_calls]
    return result


def _call(call: ToolCall) -> dict:
    return {"id": call.id, "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments)}}


def _tool_message(result: ToolResult) -> dict:
    """OpenAI has no is_error field, so an error is marked in the text."""
    content = f"Error: {result.content}" if result.is_error else result.content
    return {"role": "tool", "tool_call_id": result.call_id, "content": content}


def _tool(spec: ToolSpec) -> dict:
    return {
        "type": "function",
        "function": {"name": spec.name, "description": spec.description, "parameters": spec.parameters},
    }


def _to_llm_error(ex: APIError) -> LLMError:
    if isinstance (ex, APIConnectionError):
        return ConnectionFailed(ex.message, retry_after=retry_after(ex))

    elif isinstance (ex, RateLimitError) and ex.code == "insufficient_quota":
        return BadRequest(ex.message, retry_after=retry_after(ex))

    elif isinstance (ex, RateLimitError):
        return RateLimited(ex.message, retry_after=retry_after(ex))

    elif isinstance(ex, APIStatusError) and ex.status_code >= 500:
        return ServerError(ex.message, retry_after=retry_after(ex))

    elif isinstance (ex, APIStatusError):
        return BadRequest(ex.message, retry_after=retry_after(ex))

    else:
        return BadRequest(ex.message, retry_after=retry_after(ex))


def _usage(source) -> Usage:
    """Split OpenAI's prompt_tokens into uncached input, cache read and cache write."""
    details = getattr(source, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) or 0
    written = getattr(details, "cache_write_tokens", None) or 0
    return Usage(
        input_tokens=max(0, source.prompt_tokens - cached - written),
        output_tokens=source.completion_tokens,
        cache_creation_input_tokens=written,
        cache_read_input_tokens=cached,
    )


def _is_local(base_url: str) -> bool:
    """Ollama and other local servers still use the old parameter name."""
    host = urlparse(base_url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")
