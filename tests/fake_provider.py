"""A Provider that needs no network: it plays back a script of replies and errors."""
from dataclasses import dataclass, field

from llm_chat.core.provider import ChatRequest, Message, Stop, TextBlock, TextDelta, ToolCall, Usage
from llm_chat.core.session import ChatSession
from llm_chat.core.usage import ModelPricing, Price, UsageTracker

FAKE_MODEL = "fake-model"

# USD per 1M tokens, chosen so costs are easy to check by hand.
FAKE_PRICING = {
    FAKE_MODEL: ModelPricing(base=Price(input=1.0, output=2.0, cache_write=1.25, cache_read=0.1)),
}


@dataclass
class Reply:
    """One scripted answer from the fake API.

    chunks        text pieces sent one by one
    tool_calls    tool calls sent after the text
    input_tokens  None means "count it like a real API": system prompt + history
    error         raised after the chunks are sent (a stream that breaks midway)
    stop_reason   None means "tool_use" if there are tool calls, else "end_turn"
    usage_at_end  when the token counts arrive:
                  False - before the text, like Anthropic (message_start)
                  True  - after the text, like OpenAI (the last chunk). A stream that
                          breaks midway then reports no tokens at all.
    """
    chunks: list[str] = field(default_factory=lambda: ["ok"])
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read: int = 0
    cache_write: int = 0
    error: BaseException | None = None
    stop_reason: str | None = None
    usage_at_end: bool = False


def tool_reply(*calls: ToolCall, chunks: list[str] | None = None, **kwargs) -> Reply:
    """A reply that only calls tools, unless chunks are given."""
    return Reply(chunks or [], tool_calls=list(calls), **kwargs)


class FakeProvider:
    """chars_per_token: how the fake API counts tokens. 4 is typical for English;
    Russian text has 2-3 times more tokens per character (about 1.5-2)."""

    def __init__(self, *script, chars_per_token: float = 4.0):
        self.chars_per_token = chars_per_token
        self.supports_temperature = True
        self.script: list = list(script)
        self.requests: list[ChatRequest] = []
        self.sleeps: list[float] = []

    def queue(self, *items) -> None:
        self.script.extend(items)

    def stream(self, request: ChatRequest):
        self.requests.append(request)
        if not self.script:
            raise AssertionError("FakeProvider script is empty: the test made more requests than expected")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            item = Reply([item])

        if not item.usage_at_end:
            yield self._input_usage(request, item)
        for chunk in item.chunks:
            yield TextDelta(chunk)
        if item.error is not None:
            raise item.error
        yield from item.tool_calls
        if item.usage_at_end:
            yield self._input_usage(request, item)
        output = Message("assistant", (TextBlock("".join(item.chunks)),) + tuple(item.tool_calls))
        yield Usage(output_tokens=self.count(output) if item.output_tokens is None else item.output_tokens)
        yield Stop(item.stop_reason or ("tool_use" if item.tool_calls else "end_turn"))

    def _input_usage(self, request: ChatRequest, item: Reply) -> Usage:
        prompt = sum(self.count(m) for m in request.messages)
        if request.system:
            prompt += self.count(request.system)
        return Usage(
            input_tokens=prompt if item.input_tokens is None else item.input_tokens,
            cache_read_input_tokens=item.cache_read,
            cache_creation_input_tokens=item.cache_write,
        )

    def count(self, message: Message | str) -> int:
        """Tokens the fake API reports for one message or text."""
        size = message.size if isinstance(message, Message) else len(message)
        return estimate_tokens(size, self.chars_per_token)


def make_session(*script, chars_per_token: float = 4.0, **kwargs) -> ChatSession:
    """A ChatSession on a FakeProvider. Retries don't really wait: each delay is recorded in provider.sleeps."""
    provider = FakeProvider(*script, chars_per_token=chars_per_token)
    kwargs.setdefault("sleep", provider.sleeps.append)
    kwargs.setdefault("usage", UsageTracker(pricing=FAKE_PRICING))
    return ChatSession(provider, FAKE_MODEL, **kwargs)


def chat(session: ChatSession, content: str) -> str:
    """Run one turn to the end and return the reply text."""
    return "".join(e.text for e in session.send(content) if isinstance(e, TextDelta))


def estimate_tokens(chars: int, chars_per_token: float = 4.0) -> int:
    """A stand-in for a real tokenizer: chars_per_token characters per token,
    plus 4 tokens for the role and message framing."""
    return int(chars / chars_per_token) + 4
