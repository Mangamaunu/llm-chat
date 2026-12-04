"""The calculate tool: arithmetic without eval, over a whitelist of syntax, with limits on the work."""
import ast
import math
import operator

from ..core.provider import ToolSpec
from ..core.tools import Tool

# Longer input is refused before parsing; this also bounds the nesting depth.
MAX_LENGTH = 200
MAX_RESULT_DIGITS = 1000
# About MAX_RESULT_DIGITS decimal digits.
MAX_INT_BITS = 3322


def _power(base, exponent):
    """Refuses a power whose result would be too big, before computing it."""
    if base != 0 and exponent * math.log10(abs(base)) > MAX_RESULT_DIGITS:
        raise ValueError(f"the result would have more than {MAX_RESULT_DIGITS} digits")
    return base ** exponent


def _round(number, ndigits=None):
    """round() with a bounded ndigits: round(5, -10**8) computes 10**(10**8) and hangs."""
    if ndigits is not None and abs(ndigits) > MAX_RESULT_DIGITS:
        raise ValueError(f"round() takes at most {MAX_RESULT_DIGITS} digits")
    return round(number, ndigits)


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _power,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": _round}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str) -> str:
    """The value of the expression as text. Raises ValueError with a message the model can act on."""
    if len(expression) > MAX_LENGTH:
        raise ValueError(f"the expression is longer than {MAX_LENGTH} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError(f"not a valid expression: {expression!r}") from None
    result = _evaluate(tree.body)
    return f"{result:.15g}" if isinstance(result, float) else str(result)


def _evaluate(node: ast.expr) -> int | float:
    return _checked(_evaluate_node(node))


def _evaluate_node(node: ast.expr) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        return _FUNCTIONS[node.func.id](*(_evaluate(a) for a in node.args))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        raise ValueError("'^' is not a power here; use ** instead")
    raise ValueError(f"unsupported syntax: {ast.unparse(node)}")


def _checked(value):
    """Refuses results that are not real numbers or are too big to work with."""
    if type(value) not in (int, float):
        raise ValueError("the result is not a real number")
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise ValueError(f"the result would have more than {MAX_RESULT_DIGITS} digits")
    return value


CALCULATE = Tool(
    ToolSpec(
        name="calculate",
        description=(
            "Evaluate an arithmetic expression exactly. Use it for any calculation instead of "
            "doing the math yourself. Supports + - * / // % **, parentheses, sqrt(x), abs(x), "
            "round(x, n) and the constants pi and e."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "For example: (2 + 3) * 4 ** 2 / 7"},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    ),
    run=calculate,
)
