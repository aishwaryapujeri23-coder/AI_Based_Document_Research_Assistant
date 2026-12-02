"""Document cleaning: normalise text, drop repeated headers/footers, reflow wrapped lines.

Table-like rows (>= 2 numeric tokens) are kept on their own lines because financial
figures are the facts users most often ask about.
"""

import re
import unicodedata
from collections import Counter

from app.rag.extraction import PageText
from app.rag.text_utils import SENTENCE_END, is_bullet, is_heading, is_table_row

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SOFT_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_PAGE_NUMBER_LINE = re.compile(r"^(page\s+)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)
_EDGE_LINES = 2


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # also expands ligatures like 'ﬁ'
    text = _CONTROL_CHARS.sub("", text).replace("\r", "\n").replace("\xa0", " ")
    text = _SOFT_HYPHEN_BREAK.sub("", text)
    return re.sub(r"[ \t]+", " ", text)


def _signature(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_indexes(lines: list[str]) -> list[int]:
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    return non_empty[:_EDGE_LINES] + non_empty[-_EDGE_LINES:]


def _strip_headers_footers(pages_lines: list[list[str]], min_ratio: float = 0.5) -> list[list[str]]:
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        counts.update({_signature(lines[i]) for i in _edge_indexes(lines)})
    repeated = {
        sig for sig, n in counts.items()
        if len(pages_lines) >= 3 and n / len(pages_lines) >= min_ratio
    }
    cleaned = []
    for lines in pages_lines:
        drop = {
            i for i in _edge_indexes(lines)
            if _signature(lines[i]) in repeated or _PAGE_NUMBER_LINE.match(lines[i].strip())
        }
        cleaned.append([ln for i, ln in enumerate(lines) if i not in drop])
    return cleaned


def reflow(lines: list[str]) -> str:
    """Join wrapped prose lines into paragraphs; keep headings, bullets and table rows separate."""
    blocks: list[str] = []
    buffer: str | None = None
    for raw in lines:
        line = raw.strip()
        if not line:
            if buffer:
                blocks.append(buffer)
            buffer = None
            continue
        starts_block = buffer is None or buffer.endswith(SENTENCE_END)
        if is_table_row(line) or is_bullet(line) or (starts_block and is_heading(line)):
            if buffer:
                blocks.append(buffer)
            if is_bullet(line):
                buffer = line  # bullet text may wrap onto following lines
            else:
                blocks.append(line)
                buffer = None
            continue
        buffer = line if buffer is None else f"{buffer} {line}"
    if buffer:
        blocks.append(buffer)
    return "\n".join(blocks)


def clean_pages(pages: list[PageText]) -> list[PageText]:
    pages_lines = [_normalise(p.text).split("\n") for p in pages]
    pages_lines = _strip_headers_footers(pages_lines)
    return [PageText(p.page_number, reflow(lines)) for p, lines in zip(pages, pages_lines)]
