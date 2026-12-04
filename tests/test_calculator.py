"""The calculate tool: arithmetic, the whitelist, and the limits on input and result size."""
import inspect
import re
import time

import pytest

from llm_chat.core.provider import ToolCall
from llm_chat.core.tools import run_tool
from llm_chat.tools import calculator
from llm_chat.tools.calculator import CALCULATE, MAX_LENGTH, calculate


@pytest.mark.parametrize("expression, expected", [
    ("2+3*4", "14"),
    ("(2+3)**2/7", "3.57142857142857"),
    ("-5//2", "-3"),
    ("7 % 3", "1"),
    ("+4", "4"),
    ("2**100", "1267650600228229401496703205376"),
    ("2**-1", "0.5"),
    ("2**-5000", "0"),
    ("sqrt(2)", "1.4142135623731"),
    ("abs(-3)", "3"),
    ("round(2.567, 2)", "2.57"),
    ("round(2.5)", "2"),
    ("round(1234, -2)", "1200"),
    ("pi*2", "6.28318530717959"),
    ("e", "2.71828182845905"),
    ("0.1+0.2", "0.3"),
    ("1e308*10", "inf"),
])
def test_arithmetic(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize("expression", [
    '__import__("os")',
    '__import__("os").getcwd()',
    "().__class__",
    "().__class__.__bases__[0].__subclasses__()",
    "(1).real",
    "[1, 2][0]",
    "x+1",
    "True+1",
    "None",
    "'a'*3",
    "1j*2",
    "abs(-3, key=1)",
    "max(1, 2)",
    "(lambda: 1)()",
    "[i for i in (1, 2)]",
    "sqrt.__name__",
    "1 if 1 else 2",
    "1 < 2",
    "1 & 2",
    "~1",
    "not 1",
])
def test_anything_outside_the_whitelist_is_refused(expression):
    with pytest.raises(ValueError, match="unsupported syntax"):
        calculate(expression)


@pytest.mark.parametrize("expression", [
    "9**9**9**9",
    "(9**999)**999",
    "2**1e308",
    "0.5**-5000",
    "10**999 * 10**999",
    "10**500 * 10**500 * 10**500",
])
def test_huge_results_are_refused_quickly(expression):
    start = time.perf_counter()
    with pytest.raises(ValueError, match="more than 1000 digits"):
        calculate(expression)
    assert time.perf_counter() - start < 0.1


@pytest.mark.parametrize("expression", ["round(5, -10**999)", "round(5, -10**8)", "round(2.5, 10**999)"])
def test_round_with_huge_ndigits_is_refused_quickly(expression):
    start = time.perf_counter()
    with pytest.raises(ValueError, match="at most 1000 digits"):
        calculate(expression)
    assert time.perf_counter() - start < 0.1


def test_complex_result_is_refused():
    with pytest.raises(ValueError, match="not a real number"):
        calculate("(-8)**(1/3)")


@pytest.mark.parametrize("expression", ["1/0", "0**-1", "5 % 0"])
def test_division_by_zero(expression):
    with pytest.raises(ZeroDivisionError):
        calculate(expression)


def test_caret_gets_a_hint():
    with pytest.raises(ValueError, match=r"use \*\* instead"):
        calculate("2^10")


@pytest.mark.parametrize("expression", ["2+", "", "(" * 150, "1 = 2"])
def test_invalid_expression(expression):
    with pytest.raises(ValueError, match="not a valid expression"):
        calculate(expression)


def test_long_input_is_refused_before_parsing(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("parsed")
    monkeypatch.setattr("ast.parse", fail)
    with pytest.raises(ValueError, match=f"longer than {MAX_LENGTH} characters"):
        calculate("1" * (MAX_LENGTH + 1))


def test_input_of_max_length_is_accepted():
    assert calculate("1+" * (MAX_LENGTH // 2 - 1) + "1") == str(MAX_LENGTH // 2)


def test_eval_and_exec_are_never_called(monkeypatch):
    """compile is not patched: ast.parse itself calls it, with a flag that only builds the tree."""
    def fail(*args, **kwargs):
        raise AssertionError("eval/exec called")
    monkeypatch.setattr("builtins.eval", fail)
    monkeypatch.setattr("builtins.exec", fail)
    assert calculate("sqrt(16) + 2**3") == "12"


def test_source_has_no_eval_exec_or_compile():
    source = inspect.getsource(calculator)
    assert not re.search(r"\b(eval|exec|compile)\(", source)


def test_error_goes_to_the_model_as_a_tool_result():
    result = run_tool({"calculate": CALCULATE}, ToolCall("c1", "calculate", {"expression": "2^3"}))
    assert result.is_error
    assert "use ** instead" in result.content


def test_spec():
    spec = CALCULATE.spec
    assert spec.name == "calculate"
    assert spec.parameters["required"] == ["expression"]
    assert spec.parameters["additionalProperties"] is False
