"""Tools the model can call, and running them for ChatSession."""
from collections.abc import Callable
from dataclasses import dataclass

from .provider import ToolCall, ToolResult, ToolSpec


@dataclass(frozen=True)
class Tool:
    """A tool: what the model is told about it, and the function that runs it.

    run gets the arguments as keyword arguments; its return value is sent to the model as text.
    """
    spec: ToolSpec
    run: Callable[..., object]


def run_tool(tools: dict[str, Tool], call: ToolCall) -> ToolResult:
    """Run one call. Failures go back to the model as an error result, so it can correct itself.

    A call whose arguments couldn't be decoded isn't run: the model gets back what it sent.
    """
    tool = tools.get(call.name)
    if tool is None:
        return ToolResult(call.id, f"unknown tool '{call.name}'", is_error=True)
    if call.arguments_error is not None:
        return ToolResult(
            call.id, f"the arguments are invalid JSON: {call.arguments_error}. You sent: {call.raw_arguments}",
            is_error=True)
    try:
        output = tool.run(**call.arguments)
    except Exception as ex:
        return ToolResult(call.id, f"{type(ex).__name__}: {ex}", is_error=True)
    return ToolResult(call.id, str(output))
