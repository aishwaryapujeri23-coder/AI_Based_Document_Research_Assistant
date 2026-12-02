"""Small text heuristics shared by the cleaning and chunking steps."""

import re

_NUMBER = re.compile(r"^[\(\$€£₹-]*\d[\d,\.]*%?[\)]*[a-zA-Z]{0,2}$")
_NUMBERED_HEADING = re.compile(r"^(item\s+\d+[a-z]?\.?|(\d+\.)+\d*|[ivx]+\.|[A-Z]\.)\s+\S", re.IGNORECASE)
_BULLET = re.compile(r"^([•\-\*–▪●]|\d+[\.\)])\s+\S")
_SMALL_WORDS = {"of", "and", "the", "in", "on", "for", "to", "a", "an", "at", "by", "with", "or"}
SENTENCE_END = (".", "!", "?", ":", ";")


def word_count(text: str) -> int:
    return len(text.split())


def is_table_header(line: str) -> bool:
    """Column headers such as 'Metric FY2025 FY2024' or 'Segment Q1 Q2 2024'.

    Two or more tokens containing digits, no lowercase-initial words (so wrapped prose like 'in fiscal 2025 and 2024
    revenue' is not matched) and no sentence punctuation. Without this, a header looks like a title-case heading and
    gets split from its rows, losing the very labels that say which column is which year.
    """
    words = line.split()
    digit_tokens = sum(1 for w in words if any(c.isdigit() for c in w))
    return 2 <= len(words) <= 8 and digit_tokens >= 2 and not any(w[0].islower() for w in words) and not line.endswith((".", ":", ";"))


def is_table_row(line: str) -> bool:
    """A table line: two or more numeric tokens (e.g. 'Revenue 4,210 3,650') or a column header."""
    return sum(1 for tok in line.split() if _NUMBER.match(tok)) >= 2 or is_table_header(line)


def is_bullet(line: str) -> bool:
    return bool(_BULLET.match(line))


def is_heading(line: str) -> bool:
    words = line.split()
    if not 1 <= len(words) <= 10 or line.endswith((".", ",", ";")) or is_table_row(line):
        return False
    if is_bullet(line):
        return False
    if line.isupper() and any(c.isalpha() for c in line):
        return True
    if _NUMBERED_HEADING.match(line) and len(words) <= 9:
        return True
    # Digit-led tokens ('2025') are neutral: 'Outlook for 2026' and 'Notes to the 2025 Accounts' are headings.
    significant = [w for w in words if w.lower() not in _SMALL_WORDS and not w[0].isdigit()]
    capitalised = [w for w in significant if w[0].isupper()]
    return bool(significant) and len(capitalised) / len(significant) >= 0.8 and len(words) <= 8
