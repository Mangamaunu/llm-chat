"""The contract between ChatSession and a provider: the request it sends and the events that come back."""
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from .error import BadRequest


@dataclass(frozen=True)
class ToolCall:
    """The model asks to run a tool.

    id links the call to its ToolResult; arguments is the decoded JSON object.
    """
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Message:
    """One message of the history, in a form that doesn't depend on any API.

    A turn starts with a user message that has text. Within a turn, an assistant
    message with tool_calls is followed by a user message with their tool_results.
    """
    role: Literal["user", "assistant"]
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()

    @property
    def starts_turn(self) -> bool:
        return self.role == "user" and not self.tool_results

    @property
    def size(self) -> int:
        """Characters this message takes in a request, for estimating its share of tokens."""
        calls = sum(len(c.name) + len(json.dumps(c.arguments)) for c in self.tool_calls)
        results = sum(len(r.content) for r in self.tool_results)
        return len(self.text) + calls + results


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


def decode_arguments(tool: str, raw: str) -> dict:
    """The tool arguments the model streamed as JSON text; an empty text means no arguments."""
    try:
        arguments = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as ex:
        raise BadRequest(f"the model sent invalid JSON arguments for tool '{tool}': {ex}") from ex
    if not isinstance(arguments, dict):
        raise BadRequest(f"the model sent arguments for tool '{tool}' that are not a JSON object")
    return arguments
