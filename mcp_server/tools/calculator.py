"""calculate: exact arithmetic for the agent (percentages, growth rates, ratios).

LLMs are unreliable at arithmetic, so the agent delegates it here. The expression is parsed with
`ast` and walked against an explicit allow-list, so there is no `eval` and no way to reach names,
attributes, imports or arbitrary calls.
"""

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Annotated, Any

from pydantic import Field

from mcp_server.context import ToolContext
from mcp_server.tools.base import Envelope, ToolDefinition, ToolError, ok, tool_boundary

MAX_EXPRESSION_LENGTH = 200
MAX_AST_DEPTH = 30
MAX_EXPONENT = 100
MAX_MAGNITUDE = 10**100
MAX_ROUND_DIGITS = 12

_THOUSANDS_SEPARATOR = re.compile(r"\d,\d{3}\b")
_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS: dict[str, Callable[..., Any]] = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}


def _check_magnitude(value: float) -> float:
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolError("math_error", "The result is not a finite number.")
    if abs(value) > MAX_MAGNITUDE:
        raise ToolError("math_error", "The result is too large.")
    return value


def _evaluate(node: ast.AST, depth: int = 0) -> float:
    if depth > MAX_AST_DEPTH:
        raise ToolError("invalid_expression", "The expression is nested too deeply.")

    if isinstance(node, ast.Expression):
        return _evaluate(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("invalid_expression", "Only plain numbers are allowed.")
        return _check_magnitude(node.value)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _check_magnitude(_UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, depth + 1)))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate(node.left, depth + 1), _evaluate(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ToolError("math_error", f"Exponents larger than {MAX_EXPONENT} are not allowed.")
        try:
            result = _BINARY_OPERATORS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise ToolError("math_error", "Division by zero.") from None
        except OverflowError:
            raise ToolError("math_error", "The result is too large.") from None
        if isinstance(result, complex):  # e.g. (-8) ** 0.5
            raise ToolError("math_error", "The result is not a real number.")
        return _check_magnitude(result)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
        if node.keywords:
            raise ToolError("invalid_expression", "Keyword arguments are not allowed.")
        if not node.args:
            raise ToolError("invalid_expression", f"{node.func.id}() needs at least one argument.")
        name = node.func.id
        args = [_evaluate(arg, depth + 1) for arg in node.args]
        if name == "round" and len(args) == 2:
            if not (0 <= args[1] <= MAX_ROUND_DIGITS):
                raise ToolError("math_error", f"round() digits must be between 0 and {MAX_ROUND_DIGITS}.")
            args[1] = int(args[1])
        try:
            return _check_magnitude(_FUNCTIONS[name](*args))
        except (ValueError, TypeError) as exc:
            raise ToolError("math_error", f"{name}() failed: {exc}") from None

    raise ToolError(
        "invalid_expression",
        "Unsupported syntax. Allowed: numbers, + - * / // % **, parentheses, "
        f"and the functions {', '.join(sorted(_FUNCTIONS))}.",
    )


def evaluate_expression(expression: str) -> float:
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError("invalid_expression", f"Expression is longer than {MAX_EXPRESSION_LENGTH} characters.")
    try:
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except (SyntaxError, ValueError, RecursionError):
            raise ToolError("invalid_expression", "Could not parse the expression.") from None
        try:
            return _evaluate(tree)
        except RecursionError:
            raise ToolError("invalid_expression", "The expression is nested too deeply.") from None
    except ToolError as exc:
        # '4,210 - 3,650' is valid Python (a tuple), so the hint must cover both failure paths.
        if exc.code == "invalid_expression" and _THOUSANDS_SEPARATOR.search(expression):
            raise ToolError(exc.code, f"{exc.message} Numbers must not contain thousands separators (write 4210, not 4,210).") from None
        raise


def _format(value: float, precision: int) -> str:
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return f"{value:.{precision}f}".rstrip("0").rstrip(".")


def build(_: ToolContext) -> ToolDefinition:
    @tool_boundary("calculate")
    def calculate(
        expression: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_EXPRESSION_LENGTH,
                description=(
                    "Arithmetic expression using plain numbers (no thousands separators, no units), "
                    "e.g. '(4210 - 3650) / 3650 * 100'. Supports + - * / // % ** and parentheses, "
                    "plus abs, round, min, max, sqrt."
                ),
            ),
        ],
        precision: Annotated[int, Field(ge=0, le=10, description="Decimal places in 'formatted'.")] = 4,
    ) -> Envelope:
        value = evaluate_expression(expression)
        return ok({"expression": expression.strip(), "result": value, "formatted": _format(value, precision)})

    return ToolDefinition(
        name="calculate",
        description=(
            "Evaluate an arithmetic expression exactly. Use for ANY calculation (percentage change, "
            "ratios, sums, differences) instead of computing numbers yourself."
        ),
        fn=calculate,
    )
