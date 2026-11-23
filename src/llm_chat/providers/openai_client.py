from urllib.parse import urlparse

from openai import OpenAI, APIError, APIConnectionError, RateLimitError, APIStatusError

from ..core.chat_client import ChatClient
from ..core.error import LLMError, ConnectionFailed, RateLimited, BadRequest, ServerError, retry_after
from ..core.usage import RequestUsage


_OPENAI_FINISH_REASONS = {
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAiClient(ChatClient):
    # Ollama ignores the API key, but the OpenAI SDK requires one to be set.
    def __init__(self, base_url: str, api_key: str, model: str, **kwargs):
        super().__init__(**kwargs)
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self.model = model
        self._limit_param = "max_tokens" if _is_local(base_url) else "max_completion_tokens"

    def _stream_once(self, usage: RequestUsage, reply_parts: list[str]):
        # The OpenAI API takes the system prompt as the first message.
        conversation = self.conversation
        messages = conversation.messages
        if conversation.system:
            messages = [{"role": "system", "content": conversation.system}, *messages]

        extra = {}
        if self.temperature is not None:
            extra["temperature"] = self.temperature

        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                **{self._limit_param: self.max_tokens},
                **extra,
                stream=True,
                stream_options={"include_usage": True},
            )
            for chunk in stream:
                # With include_usage, the last chunk has the token counts and no choices.
                if chunk.usage is not None:
                    _apply_usage(usage, chunk.usage)
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.finish_reason:
                        self.last_stop_reason = _OPENAI_FINISH_REASONS.get(choice.finish_reason)

                    text = choice.delta.content
                    if text:
                        reply_parts.append(text)
                        yield text
        except APIError as ex:
            raise _to_llm_error(ex) from ex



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


def _apply_usage(target: RequestUsage, source) -> None:
    """Split OpenAI's prompt_tokens into uncached input, cache read and cache write."""
    details = getattr(source, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", None) or 0
    written = getattr(details, "cache_write_tokens", None) or 0

    target.cache_read_input_tokens = cached
    target.cache_creation_input_tokens = written
    target.input_tokens = max(0, source.prompt_tokens - cached - written)
    target.output_tokens = source.completion_tokens


def _is_local(base_url: str) -> bool:
    """Ollama and other local servers still use the old parameter name."""
    host = urlparse(base_url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")
