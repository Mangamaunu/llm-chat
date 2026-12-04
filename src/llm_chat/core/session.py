"""A chat with one model through a Provider: history, retries, usage bookkeeping and the tool loop."""
import dataclasses
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field

from .conversation import Conversation
from .error import ToolLoopLimit
from .provider import ChatRequest, Message, Provider, Stop, StopReason, TextDelta, ToolCall, ToolResult, Usage
from .retry import backoff_delay, is_retryable
from .tools import Tool, run_tool
from .usage import RequestUsage, UsageTracker

DEFAULT_MAX_TOKENS = 4096


@dataclass
class _Reply:
    """What one request to the model returned."""
    text_parts: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: StopReason | None = None

    @property
    def text(self) -> str:
        return "".join(self.text_parts)


class ChatSession:
    """One conversation with a model.

    A turn is one call of send(): the user's message, then requests to the model until it
    stops calling tools. Each request is retried on temporary errors, as long as no text
    of it was shown yet. If the turn fails, it is removed from the history.

    on_retry is called before each retry with (attempt, delay, error); the CLI prints a notice.
    sleep waits between retries; tests pass their own function instead of really sleeping.
    max_tool_rounds is how many times one turn may send tool results back to the model.
    """

    def __init__(
        self,
        provider: Provider,
        model: str,
        *,
        conversation: Conversation | None = None,
        usage: UsageTracker | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = None,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 30.0,
        max_tool_rounds: int = 10,
        sleep: Callable[[float], None] = time.sleep,
        on_retry: Callable[[int, float, Exception], None] | None = None,
    ):
        self.provider = provider
        self.model = model
        self.conversation = conversation if conversation is not None else Conversation()
        self.usage = usage if usage is not None else UsageTracker()
        self.tools = {tool.spec.name: tool for tool in tools}
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        self.max_tool_rounds = max_tool_rounds
        self.sleep = sleep
        self.on_retry = on_retry
        self.turn_usage: list[RequestUsage] = []
        self.last_trimmed = 0
        self.last_stop_reason: StopReason | None = None

    @property
    def supports_temperature(self) -> bool:
        return self.provider.supports_temperature

    @property
    def last_usage(self) -> RequestUsage | None:
        """Usage of the last request of the last finished turn."""
        return self.turn_usage[-1] if self.turn_usage else None

    def reset(self) -> None:
        """Clear the history and what is known about the last turn; the system prompt is kept."""
        self.conversation.reset()
        self.turn_usage = []
        self.last_trimmed = 0
        self.last_stop_reason = None

    def send(self, content: str) -> Iterator[TextDelta | ToolCall | ToolResult]:
        """Run one turn. Yields the reply text as it arrives, and each tool call and its result."""
        start = len(self.conversation.messages)
        self.conversation.add(Message("user", content))
        turn_usage: list[RequestUsage] = []
        rounds = 0
        try:
            while True:
                reply = yield from self._request(turn_usage)
                if not reply.tool_calls:
                    break
                if rounds == self.max_tool_rounds:
                    raise ToolLoopLimit(f"the model was still calling tools after {rounds} rounds")
                rounds += 1
                self.conversation.add(Message("assistant", reply.text, tool_calls=tuple(reply.tool_calls)))
                results = []
                for call in reply.tool_calls:
                    yield call
                    result = run_tool(self.tools, call)
                    results.append(result)
                    yield result
                self.conversation.add(Message("user", tool_results=tuple(results)))
        except BaseException:
            self.conversation.truncate(start)
            raise

        self.turn_usage = turn_usage
        self.last_stop_reason = reply.stop_reason
        if reply.text.strip():
            usage = turn_usage[-1]
            self.last_trimmed = self.conversation.add_reply(
                Message("assistant", reply.text), usage.prompt_tokens, usage.output_tokens)
        else:
            # Anthropic rejects empty assistant messages; drop the whole turn.
            self.conversation.truncate(start)
            self.last_trimmed = 0

    def _request(self, turn_usage: list[RequestUsage]) -> Generator[TextDelta, None, _Reply]:
        """One request to the model, retried on temporary errors. Returns what the model sent."""
        attempt = 0
        while True:
            usage = RequestUsage(model=self.model)
            reply = _Reply()
            try:
                for event in self.provider.stream(self._chat_request()):
                    match event:
                        case TextDelta(text=text):
                            reply.text_parts.append(text)
                            yield event
                        case ToolCall():
                            reply.tool_calls.append(event)
                        case Usage():
                            _apply_usage(usage, event)
                        case Stop(reason=reason):
                            reply.stop_reason = reason
                break
            except Exception as exc:
                self._record_unfinished(usage)
                if reply.text_parts or attempt >= self.max_retries or not is_retryable(exc):
                    raise
                delay = backoff_delay(attempt, exc, self.retry_base_delay, self.retry_max_delay)
                attempt += 1
                if self.on_retry:
                    self.on_retry(attempt, delay, exc)
                self.sleep(delay)
            except BaseException:
                self._record_unfinished(usage)
                raise
        self.usage.record(usage)
        turn_usage.append(usage)
        return reply

    def _chat_request(self) -> ChatRequest:
        return ChatRequest(
            model=self.model,
            system=self.conversation.system,
            messages=list(self.conversation.messages),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            tools=tuple(tool.spec for tool in self.tools.values()),
        )

    def _record_unfinished(self, usage: RequestUsage) -> None:
        """Record an attempt that didn't finish, if the API already reported tokens for it.

        Covers Ctrl+C (KeyboardInterrupt) and closing the stream (GeneratorExit) too: the tokens
        used so far are billed all the same. An interrupt during the retry wait isn't recorded
        again, because that attempt was already recorded before the wait.
        """
        if usage.input_tokens or usage.output_tokens:
            self.usage.record(usage)


def _apply_usage(target: RequestUsage, event: Usage) -> None:
    """Copy the token counts that the event reports."""
    for f in dataclasses.fields(event):
        value = getattr(event, f.name)
        if value is not None:
            setattr(target, f.name, value)
