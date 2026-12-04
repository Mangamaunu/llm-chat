from dataclasses import dataclass, field

from .provider import Message


@dataclass
class Conversation:
    """The system prompt and the message history, and trimming of that history.

    history_tokens is the size of system prompt + history as the API last reported
    it (prompt + reply of the last request), reduced by an estimate after trimming.
    """
    system: str = ""
    messages: list[Message] = field(default_factory=list)
    max_history_tokens: int | None = None
    trim_target_ratio: float = 0.5
    history_tokens: int = 0

    def add(self, message: Message) -> None:
        self.messages.append(message)

    def truncate(self, length: int) -> None:
        """Drop the messages after the first `length`: rolls back a turn that didn't finish."""
        del self.messages[length:]

    def add_reply(self, message: Message, prompt_tokens: int, output_tokens: int) -> int:
        """Store the final reply of a turn, update history_tokens, trim. Returns the number of messages dropped."""
        self.messages.append(message)
        self.history_tokens = prompt_tokens + output_tokens
        return self._trim()

    def reset(self) -> None:
        """Clear the history; the system prompt is kept."""
        self.messages.clear()
        self.history_tokens = 0

    def _trim(self) -> int:
        """Remove the oldest turns if the history exceeds `max_history_tokens`. Returns the number of messages removed.

        Whole turns are removed, so a tool call is never separated from its result.
        The newest turn is always kept, even if it alone is over the limit.
        """
        if not self.max_history_tokens or self.history_tokens <= self.max_history_tokens:
            return 0

        chars = len(self.system) + sum(m.size for m in self.messages)
        tokens_per_char = self.history_tokens / chars if chars else 0.25
        target = int(self.max_history_tokens * self.trim_target_ratio)
        dropped = 0

        while self.history_tokens > target and (end := self._second_turn_start()) is not None:
            freed = sum(round(m.size * tokens_per_char) for m in self.messages[:end])
            del self.messages[:end]
            self.history_tokens = max(0, self.history_tokens - freed)
            dropped += end

        return dropped

    def _second_turn_start(self) -> int | None:
        return next((i for i, m in enumerate(self.messages) if i > 0 and m.starts_turn), None)
