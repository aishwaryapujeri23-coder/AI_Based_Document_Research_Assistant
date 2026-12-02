"""Deterministic checks that keep the LLM honest: value verification, expression building,
citation parsing and numeric grounding."""

import re
from decimal import Decimal

from app.agents.schemas import CalculationPlan, Evidence

_NUMBER = re.compile(r"\d[\d,]*\.?\d*")
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
_CITATION = re.compile(r"\[(\d{1,3})\]")
_WS = re.compile(r"\s+")
MAX_FREE_LITERAL = 1000  # integer constants like 100 (for %) or 12 are fine; document figures must be placeholders


def extract_numbers(text: str) -> list[float]:
    """All numbers in text as absolute values ('4,210' -> 4210, '(512)' -> 512, '12.5%' -> 12.5)."""
    numbers = []
    for match in _NUMBER.findall(text):
        cleaned = match.replace(",", "").rstrip(".")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _contains_number(numbers: list[float], value: float) -> bool:
    return any(abs(abs(value) - n) <= 1e-9 * max(1.0, abs(n)) for n in numbers)


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def verify_values(plan: CalculationPlan, evidence: list[Evidence], query: str) -> list[str]:
    """Every extracted number must be quoted verbatim from its cited source AND appear inside that quote."""
    problems: list[str] = []
    names = [v.name for v in plan.values]
    for duplicate in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"Value name '{duplicate}' is used more than once.")
    by_index = {e.index: e for e in evidence}
    for v in plan.values:
        if v.source == 0:
            source_text = query
        elif v.source in by_index:
            source_text = by_index[v.source].text
        else:
            problems.append(f"'{v.name}': source {v.source} does not exist (valid: 0 for the question, 1-{len(evidence)}).")
            continue
        if _norm(v.quote) not in _norm(source_text):
            problems.append(f"'{v.name}': the quote was not found verbatim in source {v.source}.")
        elif not _contains_number(extract_numbers(v.quote), v.value):
            problems.append(f"'{v.name}': the number {v.value:g} does not appear in its quote.")
    return problems


def _format_number(value: float) -> str:
    text = str(int(value)) if float(value).is_integer() else format(Decimal(repr(value)), "f")
    return f"({text})" if value < 0 else text


def build_expression(plan: CalculationPlan, query: str) -> tuple[str | None, list[str]]:
    """Fill the model's template with the *verified* numbers. Returns (expression, problems)."""
    problems: list[str] = []
    known = {v.name: v.value for v in plan.values}
    used = set()
    for name in _PLACEHOLDER.findall(plan.expression):
        if name not in known:
            problems.append(f"Expression uses {{{name}}} but no such value was extracted.")
        used.add(name)
    skeleton = _PLACEHOLDER.sub(" ", plan.expression)
    if "{" in skeleton or "}" in skeleton:
        problems.append("Expression has unbalanced braces.")
    for literal in _NUMBER.findall(skeleton):
        number = float(literal.replace(",", "").rstrip(".") or 0)
        in_question = _contains_number(extract_numbers(query), number)
        if not (number.is_integer() and number <= MAX_FREE_LITERAL) and not in_question:
            problems.append(f"Expression contains the literal {literal}; put document figures in 'values' and reference them as {{name}}.")
    if problems:
        return None, problems
    expression = _PLACEHOLDER.sub(lambda m: _format_number(known[m.group(1)]), plan.expression)
    return expression, []


def extract_citations(answer: str, evidence_count: int) -> tuple[str, list[int], list[int]]:
    """Return (answer without invalid markers, cited indices in order, invalid indices removed)."""
    cited: list[int] = []
    invalid: list[int] = []

    def keep(match: re.Match) -> str:
        n = int(match.group(1))
        if 1 <= n <= evidence_count:
            if n not in cited:
                cited.append(n)
            return match.group(0)
        invalid.append(n)
        return ""

    cleaned = _CITATION.sub(keep, answer)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip(), cited, invalid


def ungrounded_numbers(answer: str, source_texts: list[str], calc_results: list[float]) -> list[str]:
    """Numbers stated in the answer that appear in no evidence, no question and no calculation result.

    Small integers (< 10) are ignored (list numbering, 'two years', ...). Calculation results match at any
    rounding from 0 to 6 decimals. This is a cheap tripwire against invented figures, not a proof.
    """
    cleaned = _CITATION.sub("", answer)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s", "", cleaned)  # list markers
    allowed = [n for t in source_texts for n in extract_numbers(t)]
    for result in calc_results:
        allowed += [round(abs(result), d) for d in range(0, 7)] + [abs(result)]
    flagged: list[str] = []
    for match in _NUMBER.findall(cleaned):
        value = float(match.replace(",", "").rstrip(".") or 0)
        if value.is_integer() and value < 10:
            continue
        if not _contains_number(allowed, value) and match.rstrip(".,") not in flagged:
            flagged.append(match.rstrip(".,"))
    return flagged
