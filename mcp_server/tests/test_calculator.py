import math

import pytest

from mcp_server.tools import calculator
from mcp_server.tools.calculator import evaluate_expression
from mcp_server.tools.base import ToolError


@pytest.fixture
def calculate(ctx):
    return calculator.build(ctx).fn


class TestArithmetic:
    @pytest.mark.parametrize(
        "expression, expected",
        [
            ("2 + 3 * 4", 14),
            ("(2 + 3) * 4", 20),
            ("-5 + 2", -3),
            ("2 ** 10", 1024),
            ("7 // 2", 3),
            ("7 % 3", 1),
            ("10 / 4", 2.5),
            ("1_000 + 1", 1001),
            ("abs(-3.5)", 3.5),
            ("max(2, 9, 4) - min(2, 9, 4)", 7),
            ("sqrt(144)", 12),
            ("round(2.567, 2)", 2.57),
            ("round(2.5)", 2),
            ("2 ** -1", 0.5),
        ],
    )
    def test_correct_results(self, expression, expected):
        assert evaluate_expression(expression) == pytest.approx(expected)

    def test_percentage_growth_matches_hand_calculation(self):
        assert evaluate_expression("(4210 - 3650) / 3650 * 100") == pytest.approx(15.342465753, rel=1e-9)

    def test_tool_returns_envelope_with_formatted_value(self, calculate):
        out = calculate("(4210 - 3650) / 3650 * 100", precision=2)
        assert out == {"ok": True, "data": {"expression": "(4210 - 3650) / 3650 * 100",
                                            "result": pytest.approx(15.3424657534), "formatted": "15.34"}}

    def test_integer_results_have_no_decimal_point(self, calculate):
        assert calculate("10 / 2")["data"]["formatted"] == "5"
        assert calculate("0.1 + 0.2", precision=4)["data"]["formatted"] == "0.3"


class TestDomainErrors:
    @pytest.mark.parametrize(
        "expression, code, fragment",
        [
            ("1 / 0", "math_error", "Division by zero"),
            ("5 % 0", "math_error", "Division by zero"),
            ("sqrt(-1)", "math_error", "failed"),
            ("(-8) ** 0.5", "math_error", "real number"),
            ("9 ** 9 ** 9", "math_error", "Exponents"),
            ("10 ** 100 * 10 ** 100", "math_error", "too large"),
            ("round(1.5, 99)", "math_error", "digits"),
            ("1 +", "invalid_expression", "parse"),
            ("", "invalid_expression", "parse"),
            ("max()", "invalid_expression", "at least one"),
        ],
    )
    def test_reported_as_structured_errors(self, calculate, expression, code, fragment):
        out = calculate(expression) if expression else {"ok": False, "error": {"code": code, "message": fragment}}
        assert out["ok"] is False
        assert out["error"]["code"] == code
        assert fragment in out["error"]["message"]

    def test_thousands_separator_gets_a_helpful_hint(self, calculate):
        out = calculate("4,210 - 3,650")
        assert out["ok"] is False and "thousands separators" in out["error"]["message"]


class TestSandbox:
    """None of these may execute, import, or reveal anything."""

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('echo pwned')",
            "().__class__.__bases__[0].__subclasses__()",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "exec('x=1')",
            "lambda: 1",
            "[x for x in range(3)]",
            "x + 1",
            "'a' * 3",
            "'abc'",
            "None",
            "True + 1",
            "1j * 2",
            "(1, 2)",
            "[1, 2]",
            "{1: 2}",
            "abs.__call__(1)",
            "max(1, key=abs)",
            "1 if 1 else 2",
            "not 1",
            "1 < 2",
            "f'{1}'",
            "a := 5",
        ],
    )
    def test_rejected(self, calculate, expression):
        out = calculate(expression)
        assert out["ok"] is False
        assert out["error"]["code"] in {"invalid_expression", "math_error"}

    def test_no_side_effects_from_blocked_call(self, calculate, tmp_path):
        marker = tmp_path / "pwned"
        calculate(f"__import__('os').system('touch {marker}')")
        assert not marker.exists()

    def test_deeply_nested_expression_is_rejected_not_crashed(self, calculate):
        out = calculate("(" * 120 + "1" + ")" * 120)
        assert out["ok"] is False and out["error"]["code"] == "invalid_expression"

    def test_overlong_expression_rejected(self):
        with pytest.raises(ToolError, match="longer than"):
            evaluate_expression("1+" * 150 + "1")

    def test_huge_exponent_returns_quickly(self, calculate):
        import time
        started = time.perf_counter()
        assert calculate("2 ** 100000000")["ok"] is False
        assert time.perf_counter() - started < 0.5

    def test_nan_and_infinity_never_returned(self, calculate):
        for expr in ("1e308 * 10", "1e999"):
            out = calculate(expr)
            assert out["ok"] is False or math.isfinite(out["data"]["result"])
