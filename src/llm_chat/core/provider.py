"""The contract between ChatSession and a provider: the request it sends and the events that come back."""
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class ToolCall:
    """The model asks to run a tool.

    id links the call to its ToolResult; arguments is the decoded JSON object.
    When the arguments the model sent couldn't be decoded, arguments is empty, raw_arguments
    is the text the model sent and arguments_error says what is wrong with it.
    """
    id: str
    name: str
    arguments: dict
    raw_arguments: str | None = None
    arguments_error: str | None = None


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False

@dataclass(frozen=True)
class TextBlock:
    text: str


ContentBlock = TextBlock | ToolCall | ToolResult


@dataclass(frozen=True)
class Message:
    """One message of the history, in a form that doesn't depend on any API.

    A turn starts with a user message that has text. Within a turn, an assistant
    message with tool_calls is followed by a user message with their tool_results.
    """
    role: Literal["user", "assistant"]
    content: tuple[ContentBlock, ...]

    def __post_init__(self) -> None:
        if not self.content:
            raise ValueError ("Content is empty")

        if self.role == "user":
            if not all(isinstance(c, (TextBlock, ToolResult)) for c in self.content):
                raise ValueError(f"When role is {self.role}, content should be TextBlock or ToolResult")
        elif self.role == "assistant":
            if not all(isinstance(c, (TextBlock, ToolCall)) for c in self.content):
                raise ValueError(f"When role is {self.role}, content should be TextBlock or ToolCall")

    @classmethod
    def user(cls, text: str) -> "Message":
        return cls("user", (TextBlock(text),))

    @classmethod
    def assistant(cls, text: str, tool_calls: Sequence[ToolCall] = ()) -> "Message":
        """Text first, then the calls, in the order the model sent them. Blank text is left out."""
        blocks = (TextBlock(text),) if text.strip() else ()
        return cls("assistant", blocks + tuple(tool_calls))

    @classmethod
    def from_tool_results(cls, results: Sequence[ToolResult]) -> "Message":
        return cls("user", tuple(results))

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(b for b in self.content if isinstance(b, ToolCall))

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        return tuple(b for b in self.content if isinstance(b, ToolResult))

    @property
    def starts_turn(self) -> bool:
        return self.role == "user" and not self.tool_results

    @property
    def size(self) -> int:
        return sum(_block_size(b) for b in self.content)

def _block_size(block: ContentBlock) -> int:
    match block:
        case TextBlock(text=text):
            return len(text)
        case ToolCall(name=name, arguments=arguments):
            return len(name) + len(json.dumps(arguments))
        case ToolResult(content=content):
            return len(content)


@dataclass(frozen=True)
class ToolSpec:
    """What the model is told about a tool. parameters is the JSON Schema of the arguments object."""
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ChatRequest:
    model: str
    system: str
    messages: Sequence[Message]
    max_tokens: int
    temperature: float | None = None
    tools: Sequence[ToolSpec] = ()


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Usage:
    """Token counts reported so far. None means this event doesn't report that count."""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


StopReason = Literal["end_turn", "tool_use", "max_tokens", "context_full", "refusal"]


@dataclass(frozen=True)
class Stop:
    reason: StopReason


Event = TextDelta | ToolCall | Usage | Stop


class Provider(Protocol):
    """One API. Sends one request and turns the reply into events; knows nothing about
    history, retries, costs or running tools.

    stream() raises the error types from core/error.py, so ChatSession can decide what to retry.
    """
    supports_temperature: bool

    def stream(self, request: ChatRequest) -> Iterator[Event]:
        ...


def decode_tool_call(call_id: str, name: str, raw: str) -> ToolCall:
    """A tool call with the arguments the model streamed as JSON text; an empty text means no arguments.

    Arguments that can't be decoded don't fail the request: the call is marked, and ChatSession
    tells the model about it.
    """
    try:
        arguments = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as ex:
        return ToolCall(call_id, name, {}, raw_arguments=raw, arguments_error=str(ex))
    if not isinstance(arguments, dict):
        return ToolCall(call_id, name, {}, raw_arguments=raw, arguments_error="not a JSON object")
    return ToolCall(call_id, name, arguments)
