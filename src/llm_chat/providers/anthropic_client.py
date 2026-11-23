import httpx2
from anthropic import Anthropic, APIError, APIStatusError, APIConnectionError

from ..core.chat_client import ChatClient
from ..core.usage import RequestUsage
from ..core.error import LLMError, ConnectionFailed, RateLimited, BadRequest, Overloaded, ServerError, retry_after


_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


_ANTHROPIC_STOP_REASONS = {
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "context_full",
    "refusal": "refusal",
}


class AnthropicClient(ChatClient):
    # Current Claude models reject sampling parameters with a 400.
    supports_temperature = False

    def __init__(self, api_key: str, model: str, **kwargs):
        super().__init__(**kwargs)
        self._client = Anthropic(api_key=api_key, max_retries=0)
        self.model = model

    def _stream_once(self, usage: RequestUsage, reply_parts: list[str]):
        try:
            stream = self._client.messages.create(
                max_tokens=self.max_tokens,
                system=self.conversation.system,
                messages=self.conversation.messages,
                model=self.model,
                stream=True,
                cache_control={"type": "ephemeral"},
            )

            for event in stream:
                if event.type == "message_start":
                    _apply_usage(usage, event.message.usage)
                elif event.type == "message_delta":
                    _apply_usage(usage, event.usage)
                    self.last_stop_reason = _ANTHROPIC_STOP_REASONS.get(event.delta.stop_reason)
                elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                    reply_parts.append(event.delta.text)
                    yield event.delta.text
        except APIError as ex:
            raise _to_llm_error(ex) from ex
        except httpx2.TransportError as ex:
            # Network failure while reading the stream; the SDK only wraps
            # these while sending the request.
            raise ConnectionFailed(f"Connection lost: {ex}") from ex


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


def _apply_usage(target: RequestUsage, source) -> None:
    """Copy the token counts that are present in an API usage object."""
    for field in _USAGE_FIELDS:
        value = getattr(source, field, None)
        if value is not None:
            setattr(target, field, value)
