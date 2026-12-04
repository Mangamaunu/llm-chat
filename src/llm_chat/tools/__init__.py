"""Tools the chat gives the model."""
from ..core.tools import Tool
from .calculator import CALCULATE
from .clock import GET_CURRENT_TIME

BUILTIN_TOOLS: tuple[Tool, ...] = (GET_CURRENT_TIME, CALCULATE)
